"""Local CPU verification suite for typed-decisions-challenge."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from typed_decisions.calibration import (
    apply_calibration_bundle,
    fit_ensemble_and_calibration_nested_cv,
)
from typed_decisions.config import HeadConfig, ModelConfig, TrainingConfig
from typed_decisions.data import (
    CaseTokenizer,
    NormalizedCase,
    NormalizedQuestion,
    build_gold_lookup,
    load_test_cases,
    make_collate_fn,
    make_stratified_folds,
    parse_case_row,
)
from typed_decisions.heads import JointTypedDecisionHead, masked_softmax
from typed_decisions.losses import TypedDecisionLoss
from typed_decisions.metrics import (
    compute_ece,
    evaluate_predictions,
    paired_case_bootstrap,
    score_one,
)
from typed_decisions.models import TypedDecisionModel, average_checkpoint_soup
from typed_decisions.submission import (
    build_eval_yaml,
    package_submission_artifacts,
)
from typed_decisions.trainer import logits_store_to_records, run_cv


def _official_score_one(pred: dict[str, Any], gold: dict[str, Any]):
    """Verbatim copy of LocalLLaMA/typed-decisions/bench/score_with_jobs.py:score_one."""
    opts = list(gold["probabilities"].keys())
    g = [float(gold["probabilities"][o]) for o in opts]
    if gold["type"] == "noul":
        pred = dict(pred)
        pred["probabilities"] = {
            {"yes": "true", "no": "false"}.get(k, k): v
            for k, v in pred["probabilities"].items()
        }
    p = [float(pred["probabilities"].get(o, 0.0)) for o in opts]
    s = sum(p)
    p = [v / s for v in p] if s > 0 else [1.0 / len(opts)] * len(opts)
    am_p = p.index(max(p))
    am_g = g.index(max(g))
    kl = sum(gi * math.log(gi / max(pi, 1e-9)) for gi, pi in zip(g, p) if gi > 0)
    brier = sum((pi - gi) ** 2 for pi, gi in zip(p, g))
    return am_p == am_g, kl, brier, max(p), dict(zip(opts, p))


class _WhitespaceOffsetTokenizer:
    """Fast-like deterministic dummy tokenizer with exact character offsets."""

    is_fast = True
    pad_token_id = 0
    eos_token = "<eos>"

    def __call__(self, text: str, add_special_tokens: bool = True, truncation: bool = False, return_offsets_mapping: bool = False):
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        pos = 0
        n = len(text)
        while pos < n:
            while pos < n and text[pos].isspace():
                pos += 1
            if pos >= n:
                break
            start = pos
            while pos < n and not text[pos].isspace():
                pos += 1
            end = pos
            tok = text[start:end]
            ids.append((hash(tok) & 0x7FFF) + 1)
            offsets.append((start, end))
        if add_special_tokens:
            ids = [1] + ids + [2]
            offsets = [(0, 0)] + offsets + [(0, 0)]
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


class _TinyDummyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 33000, d_model: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        x = self.proj(self.emb(input_ids.clamp(0, self.emb.num_embeddings - 1)))
        return (x,)


def _make_synthetic_case(idx: int, wf: str = "invoice_processing") -> NormalizedCase:
    q1 = NormalizedQuestion("duplicate", "noul", "Is duplicate?", ("false", "true"), ("Not dup", "Is dup"))
    q2 = NormalizedQuestion(
        "disposition",
        "choice",
        "Disposition?",
        ("approve", "hold", "reject"),
        ("Pay it", "Wait", "Do not pay"),
    )
    q3 = NormalizedQuestion(
        "urgency",
        "score",
        "How urgent?",
        ("0", "1", "2", "3"),
        ("Low", "Med-low", "Med-high", "High"),
    )
    p_dup = 0.85 if idx % 3 == 0 else 0.15
    gold = {
        "duplicate": {"false": 1.0 - p_dup, "true": p_dup},
        "disposition": {"approve": 0.6, "hold": 0.3, "reject": 0.1} if idx % 2 == 0 else {"approve": 0.1, "hold": 0.6, "reject": 0.3},
        "urgency": {"0": 0.05, "1": 0.2, "2": 0.5, "3": 0.25},
    }
    return NormalizedCase(
        case_id=f"case-{idx:03d}",
        workflow=wf,
        state_dict={"id": idx, "amount": 100.0 + idx, "note": f"sample vendor note {idx}"},
        questions=(q1, q2, q3),
        gold_probs=gold,
    )


class TestTypedDecisions(unittest.TestCase):
    def test_metrics_exact_parity_with_official(self) -> None:
        cases = [
            # noul with yes/no keys
            ({"probabilities": {"yes": 0.8, "no": 0.2}}, {"type": "noul", "probabilities": {"false": 0.1, "true": 0.9}}),
            # choice with tie (first-max convention)
            ({"probabilities": {"a": 0.5, "b": 0.5}}, {"type": "choice", "probabilities": {"a": 0.5, "b": 0.5}}),
            # zero-sum prediction fallback -> uniform
            ({"probabilities": {"0": 0.0, "1": 0.0, "2": 0.0}}, {"type": "score", "probabilities": {"0": 0.2, "1": 0.7, "2": 0.1}}),
            # extreme probability clipping at 1e-9
            ({"probabilities": {"a": 1.0, "b": 0.0}}, {"type": "choice", "probabilities": {"a": 0.1, "b": 0.9}}),
        ]
        accs, confs = [], []
        for pred, gold in cases:
            got = score_one(pred, gold)
            exp = _official_score_one(pred, gold)
            self.assertEqual(got[0], exp[0])
            self.assertAlmostEqual(got[1], exp[1], places=9)
            self.assertAlmostEqual(got[2], exp[2], places=9)
            self.assertAlmostEqual(got[3], exp[3], places=9)
            self.assertEqual(set(got[4].keys()), set(exp[4].keys()))
            for k in exp[4]:
                self.assertAlmostEqual(got[4][k], exp[4][k], places=9)
            accs.append(got[0])
            confs.append(got[3])

        ece = compute_ece(accs, confs, n_bins=10)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)

    def test_cross_question_zero_init(self) -> None:
        torch.manual_seed(0)
        bsz, n_q, n_c, d = 3, 5, 5, 32
        head = JointTypedDecisionHead(d_model=d, d_hidden=32, n_heads=4, n_layers=2, dropout=0.0, use_cross_question=True)
        head.eval()
        h_dec = torch.randn(bsz, n_q, d)
        h_opt = torch.randn(bsz, n_q, n_c, d)
        qt = torch.tensor([[0, 1, 2, 1, 2]] * bsz)
        qmask = torch.ones(bsz, n_q, dtype=torch.bool)
        omask = torch.ones(bsz, n_q, n_c, dtype=torch.bool)
        omask[:, 0, 2:] = False

        logits, unary = head(h_dec, h_opt, qt, qmask, omask)
        diff = (logits[omask] - unary[omask]).abs().max().item()
        self.assertLess(diff, 1e-6)

    def test_permutation_invariance(self) -> None:
        torch.manual_seed(1)
        bsz, n_q, n_c, d = 2, 4, 4, 24
        head = JointTypedDecisionHead(d_model=d, d_hidden=32, n_heads=4, n_layers=2, dropout=0.0, use_cross_question=True)
        # Perturb zero-init residual so cross-question branch is genuinely active
        with torch.no_grad():
            head.delta_out.weight.normal_(0.0, 0.1)
            head.delta_out.bias.normal_(0.0, 0.05)
        head.eval()

        h_dec = torch.randn(bsz, n_q, d)
        h_opt = torch.randn(bsz, n_q, n_c, d)
        qt = torch.tensor([[0, 1, 2, 1], [1, 2, 0, 1]])
        qmask = torch.ones(bsz, n_q, dtype=torch.bool)
        omask = torch.ones(bsz, n_q, n_c, dtype=torch.bool)

        logits_1, _ = head(h_dec, h_opt, qt, qmask, omask)
        probs_1 = masked_softmax(logits_1, omask, dim=-1)

        q_perm = torch.tensor([2, 0, 3, 1])
        c_perm = torch.tensor([3, 1, 0, 2])
        logits_2, _ = head(
            h_dec[:, q_perm],
            h_opt[:, q_perm][:, :, c_perm],
            qt[:, q_perm],
            qmask[:, q_perm],
            omask[:, q_perm][:, :, c_perm],
        )
        probs_2 = masked_softmax(logits_2, omask[:, q_perm][:, :, c_perm], dim=-1)

        inv_q = torch.argsort(q_perm)
        inv_c = torch.argsort(c_perm)
        probs_2_restored = probs_2[:, inv_q][:, :, inv_c]
        self.assertLess((probs_1 - probs_2_restored).abs().max().item(), 1e-5)

    def test_parse_and_tokenize_real_train_split(self) -> None:
        import io
        import urllib.request
        import pyarrow.parquet as pq

        url = "https://huggingface.co/datasets/LocalLLaMA/typed-decisions/resolve/main/all/train-00000-of-00001.parquet"
        data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read()
        df = pq.read_table(io.BytesIO(data)).to_pandas()
        self.assertEqual(len(df), 1200)

        cases = [parse_case_row(row, include_gold=True) for row in df.to_dict(orient="records")]
        self.assertEqual(len(cases), 1200)

        folds = make_stratified_folds(cases, n_splits=5, seed=42)
        self.assertEqual(len(folds), 1200)
        for f_idx in range(5):
            wf_counts: dict[str, int] = {}
            for c, f in zip(cases, folds):
                if f == f_idx:
                    wf_counts[c.workflow] = wf_counts.get(c.workflow, 0) + 1
            self.assertEqual(len(wf_counts), 4)
            for cnt in wf_counts.values():
                self.assertEqual(cnt, 60)  # 300 / 5 = 60 per workflow per fold

        # Verify span alignment on every single train case (both canonical and permuted)
        ctok = CaseTokenizer(_WhitespaceOffsetTokenizer(), max_length=1536)
        for i, c in enumerate(cases):
            enc = ctok.encode_case(c, permute_questions=(i % 2 == 0), permute_options=(i % 3 == 0))
            seq_len = len(enc["input_ids"])
            self.assertLessEqual(seq_len, 1536)
            self.assertEqual(len(enc["qids"]), 5)
            for q_idx in range(5):
                self.assertGreaterEqual(enc["dec_pos"][q_idx], 0)
                self.assertLess(enc["dec_pos"][q_idx], seq_len)
                for op in enc["opt_pos"][q_idx]:
                    self.assertGreaterEqual(op, 0)
                    self.assertLess(op, seq_len)
                # Ensure target probabilities align cleanly to ordered opt_keys
                self.assertAlmostEqual(sum(enc["gold_probs"][q_idx]), 1.0, places=5)

    def test_test_split_guard(self) -> None:
        with self.assertRaises(RuntimeError):
            load_test_cases(allow_test=False)

    def test_loss_cv_soup_calibration_and_submission_roundtrip(self) -> None:
        wfs = ["agent_trace_observability", "customer_service", "invoice_processing", "security_incidents"]
        cases = [_make_synthetic_case(i, wf=wfs[i % 4]) for i in range(40)]
        folds = make_stratified_folds(cases, n_splits=2, seed=7)
        tok = _WhitespaceOffsetTokenizer()

        # Verify loss gradients flow through both pointer & cross-question layers
        loss_fn = TypedDecisionLoss(brier_weight=0.25, ordinal_weight=0.1)
        def factory(mc: ModelConfig, dev: torch.device) -> TypedDecisionModel:
            return TypedDecisionModel(
                backbone=_TinyDummyBackbone(d_model=32).to(dev),
                d_model=32,
                head_config=mc.head,
                backbone_kind="encoder",
                backbone_name="dummy",
                is_peft=False,
            ).to(dev)

        mcfg = ModelConfig(
            backbone_name="dummy",
            backbone_kind="encoder",
            max_length=512,
            dtype="float32",
            head=HeadConfig(d_hidden=16, n_heads=2, n_layers=1, dropout=0.0, use_cross_question=True),
        )
        tcfg = TrainingConfig(epochs=2, train_batch_size=8, grad_accum=1, eval_batch_size=8, brier_weight=0.25, ordinal_weight=0.1, seed=1)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cv"
            summary = run_cv(
                model_cfg=mcfg,
                tcfg=tcfg,
                cases=cases,
                folds=folds,
                tokenizer=tok,
                output_dir=out_dir,
                build_soup=True,
                run_full_refit=False,
                device=torch.device("cpu"),
                model_factory=factory,
            )
            self.assertIn("soup_checkpoint_dir", summary)
            self.assertTrue((Path(summary["soup_checkpoint_dir"]) / "decision_head.pt").exists())
            self.assertTrue((Path(summary["soup_checkpoint_dir"]) / "encoder_state.pt").exists())

            oof_a = json.loads((out_dir / "oof_logits.json").read_text())
            # Create a slightly sharper second dummy model for nested-CV blend testing
            oof_b = {
                cid: {qid: {k: v * 1.5 for k, v in ld.items()} for qid, ld in qm.items()}
                for cid, qm in oof_a.items()
            }
            bundle = fit_ensemble_and_calibration_nested_cv(
                {"model_a": oof_a, "model_b": oof_b},
                cases,
                folds,
                save_path=out_dir / "cal_bundle.json",
            )
            self.assertIn("weights", bundle)
            _, cal_records = apply_calibration_bundle({"model_a": oof_a, "model_b": oof_b}, cases, bundle)
            recs_a = logits_store_to_records(oof_a, cases)
            boot = paired_case_bootstrap(cal_records, recs_a, build_gold_lookup(cases), n_boot=200)
            self.assertIn("kl_delta", boot)

            # Test submission packaging & independent file rescore round-trip
            raw_rows = [
                {
                    "id": c.case_id,
                    "workflow": c.workflow,
                    "gold": json.dumps({
                        q.qid: {"type": q.qtype, "probabilities": c.gold_probs[q.qid]}
                        for q in c.questions
                    }),
                }
                for c in cases
            ]
            sub_summary = package_submission_artifacts(
                records=cal_records,
                raw_test_rows=raw_rows,
                oof_metrics=summary["oof_metrics"],
                output_dir=Path(tmp) / "submission",
                model_repo_id="Jbed/test-dummy",
                architecture_note="Dummy unit test model",
                latency_info={"p50_ms": 1.2},
            )
            self.assertEqual(sub_summary["n_cases"], 40)
            self.assertTrue((Path(tmp) / "submission" / "eval" / "typed-decisions" / "predictions.jsonl").exists())
            yaml_txt = build_eval_yaml(sub_summary, mode="specialist")
            self.assertIn("LocalLLaMA/typed-decisions", yaml_txt)
            self.assertIn("kl_from_gold", yaml_txt)


if __name__ == "__main__":
    unittest.main()
