"""5-fold CV trainer, EMA, 2x Q-order TTA, LoRA soup/refit helpers, and latency profiler."""

from __future__ import annotations

import copy
import gc
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ModelConfig, TrainingConfig, seed_everything
from .data import (
    CaseTokenizer,
    NormalizedCase,
    TypedDecisionDataset,
    build_gold_lookup,
    make_collate_fn,
)
from .losses import TypedDecisionLoss
from .metrics import evaluate_predictions
from .models import TypedDecisionModel, average_checkpoint_soup


class TrainableEMA:
    """Lightweight Exponential Moving Average tracking only trainable parameters."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.99):
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().float().clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def apply(self, model: torch.nn.Module) -> None:
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.detach().clone()
                param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def restore(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.backup:
                param.copy_(self.backup[name])
        self.backup = {}


def _softmax_dict(logits_dict: dict[str, float]) -> dict[str, float]:
    keys = list(logits_dict.keys())
    vals = np.array([float(logits_dict[k]) for k in keys], dtype=np.float64)
    vals = vals - vals.max()
    ex = np.exp(vals)
    probs = ex / max(ex.sum(), 1e-12)
    return {k: float(p) for k, p in zip(keys, probs)}


def logits_store_to_records(
    logits_store: dict[str, dict[str, Any]],
    cases: Sequence[NormalizedCase],
) -> list[dict[str, Any]]:
    """Convert canonical raw logits dict into `predictions.jsonl`-compatible records."""
    records: list[dict[str, Any]] = []
    for c in cases:
        case_entry = logits_store.get(c.case_id, {})
        for q in c.questions:
            l_dict = case_entry.get(q.qid)
            if l_dict is None:
                probs = {ok: 1.0 / len(q.option_keys) for ok in q.option_keys}
            else:
                probs = _softmax_dict(l_dict)
            records.append(
                {
                    "id": c.case_id,
                    "workflow": c.workflow,
                    "question": q.qid,
                    "type": q.qtype,
                    "probabilities": probs,
                }
            )
    return records


@torch.no_grad()
def _predict_single_order(
    model: TypedDecisionModel,
    cases: Sequence[NormalizedCase],
    case_tokenizer: CaseTokenizer,
    eval_batch_size: int,
    device: torch.device,
    *,
    reverse_questions: bool = False,
) -> dict[str, dict[str, dict[str, float]]]:
    ds = TypedDecisionDataset(
        cases,
        case_tokenizer,
        permute_questions=False,
        permute_options=False,
        reverse_questions=reverse_questions,
    )
    pad_id = int(case_tokenizer.tokenizer.pad_token_id or 0)
    loader = DataLoader(
        ds,
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(pad_id),
    )

    out: dict[str, dict[str, dict[str, float]]] = {}
    for batch in loader:
        logits, _ = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            dec_pos=batch["dec_pos"].to(device),
            opt_pos=batch["opt_pos"].to(device),
            q_type_ids=batch["q_type_ids"].to(device),
            question_mask=batch["question_mask"].to(device),
            option_mask=batch["option_mask"].to(device),
        )
        logits_cpu = logits.float().cpu().numpy()
        for i, cid in enumerate(batch["case_ids"]):
            case_dict: dict[str, dict[str, float]] = {}
            for q_idx, qid in enumerate(batch["qids"][i]):
                ok_list = batch["opt_keys"][i][q_idx]
                case_dict[qid] = {
                    ok: float(logits_cpu[i, q_idx, c_idx])
                    for c_idx, ok in enumerate(ok_list)
                }
            out[cid] = case_dict
    return out


@torch.no_grad()
def predict_cases(
    model: TypedDecisionModel,
    cases: Sequence[NormalizedCase],
    case_tokenizer: CaseTokenizer,
    eval_batch_size: int,
    device: torch.device,
    *,
    use_tta: bool = False,
) -> tuple[dict[str, dict[str, dict[str, float]]], list[dict[str, Any]]]:
    """Run single-pass inference (optionally averaging forward + reverse Q-order TTA)."""
    was_training = model.training
    model.eval()

    fwd = _predict_single_order(
        model, cases, case_tokenizer, eval_batch_size, device, reverse_questions=False
    )
    if use_tta:
        rev = _predict_single_order(
            model, cases, case_tokenizer, eval_batch_size, device, reverse_questions=True
        )
        merged: dict[str, dict[str, dict[str, float]]] = {}
        for c in cases:
            cid = c.case_id
            merged[cid] = {}
            for q in c.questions:
                merged[cid][q.qid] = {
                    ok: 0.5 * (fwd[cid][q.qid][ok] + rev[cid][q.qid][ok])
                    for ok in q.option_keys
                }
        logits_store = merged
    else:
        logits_store = fwd

    if was_training:
        model.train()
    records = logits_store_to_records(logits_store, cases)
    return logits_store, records


@torch.no_grad()
def measure_serial_latency(
    model: TypedDecisionModel,
    cases: Sequence[NormalizedCase],
    case_tokenizer: CaseTokenizer,
    device: torch.device,
    *,
    n_warmup: int = 10,
    n_cases: int = 100,
    use_tta: bool = False,
) -> dict[str, float]:
    """Measure true batch-size-1 serial latency (p50/p95 ms per case)."""
    model.eval()
    subset = list(cases[: min(n_cases, len(cases))])
    pad_id = int(case_tokenizer.tokenizer.pad_token_id or 0)
    collate = make_collate_fn(pad_id)

    def run_one(case: NormalizedCase) -> None:
        orders = (False, True) if use_tta else (False,)
        for rev in orders:
            item = case_tokenizer.encode_case(case, reverse_questions=rev)
            batch = collate([item])
            model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                dec_pos=batch["dec_pos"].to(device),
                opt_pos=batch["opt_pos"].to(device),
                q_type_ids=batch["q_type_ids"].to(device),
                question_mask=batch["question_mask"].to(device),
                option_mask=batch["option_mask"].to(device),
            )

    for c in subset[: min(n_warmup, len(subset))]:
        run_one(c)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    times_ms: list[float] = []
    for c in subset:
        t0 = time.perf_counter()
        run_one(c)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "n_cases": len(times_ms),
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "mean_ms": float(np.mean(times_ms)),
        "use_tta": bool(use_tta),
    }


def _build_optimizer_and_scheduler(
    model: TypedDecisionModel,
    tcfg: TrainingConfig,
    total_steps: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    groups = [
        {"params": backbone_params, "lr": tcfg.backbone_lr, "weight_decay": tcfg.weight_decay},
        {"params": head_params, "lr": tcfg.backbone_lr * tcfg.head_lr_mult, "weight_decay": tcfg.weight_decay},
    ]
    optimizer = torch.optim.AdamW(groups)
    warmup_steps = max(int(total_steps * tcfg.warmup_ratio), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def train_single_fold(
    model_cfg: ModelConfig,
    tcfg: TrainingConfig,
    train_cases: Sequence[NormalizedCase],
    val_cases: Sequence[NormalizedCase] | None,
    tokenizer: Any,
    output_dir: str | Path,
    *,
    fold_idx: int = 0,
    device: torch.device | None = None,
    model_factory: Callable[[ModelConfig, torch.device], TypedDecisionModel] | None = None,
) -> dict[str, Any]:
    """Train one fold (or full-data refit when `val_cases=None`), saving best checkpoint & OOF logits."""
    fold_seed = tcfg.seed + fold_idx * 101
    seed_everything(fold_seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    case_tok = CaseTokenizer(tokenizer, max_length=model_cfg.max_length)
    pad_id = int(case_tok.tokenizer.pad_token_id or 0)
    collate_fn = make_collate_fn(pad_id)

    factory = model_factory or (lambda mc, d: TypedDecisionModel.from_model_config(mc, device=d))
    model = factory(model_cfg, dev)
    criterion = TypedDecisionLoss(brier_weight=tcfg.brier_weight, ordinal_weight=tcfg.ordinal_weight)

    steps_per_epoch = math.ceil(len(train_cases) / max(tcfg.train_batch_size * tcfg.grad_accum, 1))
    total_steps = max(steps_per_epoch * tcfg.epochs, 1)
    optimizer, scheduler = _build_optimizer_and_scheduler(model, tcfg, total_steps)
    ema = TrainableEMA(model, decay=tcfg.ema_decay) if tcfg.ema_decay > 0 else None

    val_gold = build_gold_lookup(val_cases) if val_cases else {}
    best_kl = float("inf")
    best_acc = -1.0
    best_epoch = tcfg.epochs
    best_metrics: dict[str, Any] | None = None
    best_oof_logits: dict[str, dict[str, dict[str, float]]] = {}
    history: list[dict[str, Any]] = []

    t_start = time.time()
    for epoch in range(1, tcfg.epochs + 1):
        model.train()
        train_ds = TypedDecisionDataset(
            train_cases,
            case_tok,
            permute_questions=tcfg.permute_questions,
            permute_options=tcfg.permute_options,
            seed=fold_seed + epoch * 17,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=tcfg.train_batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0,
        )

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0
        for step_idx, batch in enumerate(train_loader, start=1):
            logits, _ = model(
                input_ids=batch["input_ids"].to(dev),
                attention_mask=batch["attention_mask"].to(dev),
                dec_pos=batch["dec_pos"].to(dev),
                opt_pos=batch["opt_pos"].to(dev),
                q_type_ids=batch["q_type_ids"].to(dev),
                question_mask=batch["question_mask"].to(dev),
                option_mask=batch["option_mask"].to(dev),
            )
            loss, _ = criterion(
                logits,
                batch["gold_probs"].to(dev),
                batch["q_type_ids"].to(dev),
                batch["question_mask"].to(dev),
                batch["option_mask"].to(dev),
            )
            (loss / tcfg.grad_accum).backward()
            running_loss += float(loss.detach().item())
            n_batches += 1

            if step_idx % tcfg.grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    tcfg.max_grad_norm,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)

        avg_loss = running_loss / max(n_batches, 1)
        row_log: dict[str, Any] = {"epoch": epoch, "train_loss": avg_loss}

        if val_cases:
            if ema is not None:
                ema.apply(model)
            oof_logits, val_records = predict_cases(
                model, val_cases, case_tok, tcfg.eval_batch_size, dev, use_tta=tcfg.use_tta
            )
            val_metrics = evaluate_predictions(val_records, val_gold)
            row_log.update(
                {
                    "val_accuracy": val_metrics["accuracy"],
                    "val_kl": val_metrics["kl_from_gold"],
                    "val_brier": val_metrics["brier"],
                    "val_ece": val_metrics["ece"],
                }
            )
            is_better = (
                val_metrics["kl_from_gold"] < best_kl - 1e-5
                or (
                    abs(val_metrics["kl_from_gold"] - best_kl) <= 1e-4
                    and val_metrics["accuracy"] > best_acc
                )
            )
            if is_better:
                best_kl = val_metrics["kl_from_gold"]
                best_acc = val_metrics["accuracy"]
                best_epoch = epoch
                best_metrics = val_metrics
                best_oof_logits = oof_logits
                model.save_checkpoint(
                    out,
                    extra_meta={"fold": fold_idx, "best_epoch": best_epoch, "val_metrics": {
                        k: val_metrics[k] for k in ("accuracy", "kl_from_gold", "brier", "ece")
                    }},
                )
            if ema is not None:
                ema.restore(model)

            print(
                f"[fold {fold_idx} ep {epoch:02d}/{tcfg.epochs:02d}] "
                f"loss={avg_loss:.4f} | val_acc={val_metrics['accuracy']:.4f} "
                f"kl={val_metrics['kl_from_gold']:.4f} brier={val_metrics['brier']:.4f} "
                f"ece={val_metrics['ece']:.4f}"
                + (" *" if is_better else ""),
                flush=True,
            )
        else:
            print(f"[refit ep {epoch:02d}/{tcfg.epochs:02d}] loss={avg_loss:.4f}", flush=True)

        history.append(row_log)

    if not val_cases:
        if ema is not None:
            ema.apply(model)
        model.save_checkpoint(out, extra_meta={"fold": "refit", "epochs": tcfg.epochs})
        if ema is not None:
            ema.restore(model)

    elapsed_s = time.time() - t_start
    if val_cases:
        (out / "oof_logits.json").write_text(json.dumps(best_oof_logits), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Clean up VRAM between folds
    del model, optimizer, scheduler, ema
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "fold": fold_idx,
        "checkpoint_dir": str(out),
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "oof_logits": best_oof_logits,
        "elapsed_s": elapsed_s,
        "history": history,
    }


def run_cv(
    model_cfg: ModelConfig,
    tcfg: TrainingConfig,
    cases: Sequence[NormalizedCase],
    folds: Sequence[int],
    tokenizer: Any,
    output_dir: str | Path,
    *,
    fold_indices: Sequence[int] | None = None,
    build_soup: bool = True,
    run_full_refit: bool = False,
    device: torch.device | None = None,
    model_factory: Callable[[ModelConfig, torch.device], TypedDecisionModel] | None = None,
) -> dict[str, Any]:
    """Run stratified K-fold CV, save complete OOF logits, and optionally build LoRA soup / refit."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    target_folds = list(fold_indices) if fold_indices is not None else sorted(set(folds))

    oof_logits: dict[str, dict[str, dict[str, float]]] = {}
    fold_results: list[dict[str, Any]] = []
    ckpt_dirs: list[Path] = []
    best_epochs: list[int] = []

    for f_idx in target_folds:
        tr = [c for c, f in zip(cases, folds) if f != f_idx]
        va = [c for c, f in zip(cases, folds) if f == f_idx]
        res = train_single_fold(
            model_cfg=model_cfg,
            tcfg=tcfg,
            train_cases=tr,
            val_cases=va,
            tokenizer=tokenizer,
            output_dir=out / f"fold_{f_idx}",
            fold_idx=f_idx,
            device=device,
            model_factory=model_factory,
        )
        oof_logits.update(res["oof_logits"])
        ckpt_dirs.append(Path(res["checkpoint_dir"]))
        best_epochs.append(int(res["best_epoch"]))
        fold_results.append({k: v for k, v in res.items() if k != "oof_logits"})

    eval_cases = [c for c, f in zip(cases, folds) if f in set(target_folds)]
    oof_records = logits_store_to_records(oof_logits, eval_cases)
    oof_metrics = evaluate_predictions(oof_records, build_gold_lookup(eval_cases))

    (out / "oof_logits.json").write_text(json.dumps(oof_logits), encoding="utf-8")
    (out / "oof_metrics.json").write_text(json.dumps(oof_metrics, indent=2), encoding="utf-8")
    summary: dict[str, Any] = {
        "backbone_name": model_cfg.backbone_name,
        "backbone_kind": model_cfg.backbone_kind,
        "folds": target_folds,
        "best_epochs": best_epochs,
        "median_best_epoch": int(round(statistics.median(best_epochs))),
        "oof_metrics": oof_metrics,
        "checkpoint_dirs": [str(p) for p in ckpt_dirs],
        "fold_results": fold_results,
    }

    if build_soup and len(ckpt_dirs) > 1:
        soup_dir = average_checkpoint_soup(ckpt_dirs, out / "soup_checkpoint")
        summary["soup_checkpoint_dir"] = str(soup_dir)
        print(f"[cv] Built single-checkpoint weight soup at {soup_dir}", flush=True)

    if run_full_refit and len(target_folds) == len(set(folds)):
        refit_cfg = copy.deepcopy(tcfg)
        refit_cfg.epochs = max(summary["median_best_epoch"], 1)
        refit_res = train_single_fold(
            model_cfg=model_cfg,
            tcfg=refit_cfg,
            train_cases=cases,
            val_cases=None,
            tokenizer=tokenizer,
            output_dir=out / "full_refit_checkpoint",
            fold_idx=0,
            device=device,
            model_factory=model_factory,
        )
        summary["full_refit_checkpoint_dir"] = refit_res["checkpoint_dir"]
        print(f"[cv] Built full-train refit checkpoint ({refit_cfg.epochs} epochs) at {refit_res['checkpoint_dir']}", flush=True)

    (out / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[cv DONE] {model_cfg.backbone_name} | OOF acc={oof_metrics['accuracy']:.4f} "
        f"kl={oof_metrics['kl_from_gold']:.4f} brier={oof_metrics['brier']:.4f} "
        f"ece={oof_metrics['ece']:.4f} | best_epochs={best_epochs}",
        flush=True,
    )
    return summary
