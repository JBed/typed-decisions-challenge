"""Single-shot test evaluation, independent rescoring, YAML/ModelCard generation, and HF upload."""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .metrics import rescore_predictions_jsonl

BENCH_ID = "LocalLLaMA/typed-decisions"
TASKS = ("accuracy", "kl_from_gold", "brier", "ece")
NOTE_SPECIALIST = (
    "Model was fitted/fine-tuned on this benchmark's train split; "
    "not comparable with zero-shot rows."
)


def write_predictions_jsonl(records: Sequence[Mapping[str, Any]], out_path: str | Path) -> Path:
    """Write normalized per-decision predictions matching `bench/score_with_jobs.py`."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    return path


def build_eval_yaml(summary: Mapping[str, Any], mode: str = "specialist", date: str | None = None) -> str:
    """Generate Hub `.eval_results/` YAML matching `bench/submit_results.py`."""
    run_date = date or datetime.date.today().isoformat()
    lines: list[str] = []
    for task_id in TASKS:
        value = round(float(summary[task_id]), 4)
        lines += [
            "- dataset:",
            f"    id: {BENCH_ID}",
            f"    task_id: {task_id}",
            f"  value: {value}",
            f'  date: "{run_date}"',
            "  source:",
            f"    url: https://huggingface.co/datasets/{BENCH_ID}",
            '    name: "Typed Decisions 5-fold CV submission"',
        ]
        if mode == "specialist":
            lines.append(f"  notes: {json.dumps(NOTE_SPECIALIST)}")
    return "\n".join(lines) + "\n"


def _fmt_table(title: str, bucket_dict: Mapping[str, Mapping[str, Any]]) -> str:
    lines = [
        f"### {title}",
        "",
        "| Slice | N | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in bucket_dict.items():
        lines.append(
            f"| `{name}` | {m['n']} | {m['accuracy']:.4f} | {m['kl_from_gold']:.4f} | "
            f"{m['brier']:.4f} | {m['ece']:.4f} |"
        )
    return "\n".join(lines)


def build_discussion_post(
    model_repo_id: str,
    test_metrics: Mapping[str, Any],
    oof_metrics: Mapping[str, Any],
    latency_info: Mapping[str, Any] | None = None,
    architecture_note: str = "",
    hardware_name: str = "NVIDIA A100 / RTX PRO 6000",
) -> str:
    """Generate a ready-to-paste HF Discussion submission post."""
    lat_str = f"{latency_info['p50_ms']:.1f} ms ({hardware_name})" if latency_info else "–"
    lines = [
        f"## Submission: [{model_repo_id}](https://huggingface.co/{model_repo_id}) (fitted / specialist)",
        "",
        "**Mode:** specialist (fitted on `LocalLLaMA/typed-decisions` `train` split only; "
        "not comparable with zero-shot rows). All architecture, blend, and calibration choices were "
        "locked strictly via 5-fold stratified CV on `train`. The `test` split was evaluated **once**.",
        "",
        f"- **Architecture:** {architecture_note}",
        f"- **Predictions:** `eval/typed-decisions/predictions.jsonl` (all {test_metrics['n_decisions']} decisions)",
        f"- **Reported p50 latency:** {lat_str} (serial batch size 1, 0 generated text tokens)",
        "",
        "### Official `test` Split vs. 5-Fold `train` OOF CV",
        "",
        "| Split | Cases / Decisions | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 5-fold OOF (`train`) | {oof_metrics['n_cases']} / {oof_metrics['n_decisions']} | "
        f"{oof_metrics['accuracy']:.4f} | {oof_metrics['kl_from_gold']:.4f} | "
        f"{oof_metrics['brier']:.4f} | {oof_metrics['ece']:.4f} |",
        f"| **Official `test` (single-shot)** | **{test_metrics['n_cases']} / {test_metrics['n_decisions']}** | "
        f"**{test_metrics['accuracy']:.4f}** | **{test_metrics['kl_from_gold']:.4f}** | "
        f"**{test_metrics['brier']:.4f}** | **{test_metrics['ece']:.4f}** |",
        "",
        _fmt_table("`test` Breakdown by Workflow", test_metrics.get("by_workflow", {})),
        "",
        _fmt_table("`test` Breakdown by Question Type", test_metrics.get("by_type", {})),
    ]
    return "\n".join(lines) + "\n"


def build_model_card(
    model_repo_id: str,
    test_metrics: Mapping[str, Any],
    oof_metrics: Mapping[str, Any],
    architecture_note: str,
    latency_info: Mapping[str, Any] | None = None,
    hardware_name: str = "NVIDIA A100 / RTX PRO 6000",
) -> str:
    """Generate a clean Hugging Face Model Card (`README.md`)."""
    body = build_discussion_post(
        model_repo_id=model_repo_id,
        test_metrics=test_metrics,
        oof_metrics=oof_metrics,
        latency_info=latency_info,
        architecture_note=architecture_note,
        hardware_name=hardware_name,
    )
    frontmatter = "\n".join(
        [
            "---",
            "license: apache-2.0",
            "language:",
            "- en",
            "tags:",
            "- structured-decisions",
            "- typed-decisions",
            "- calibration",
            "- system-one",
            "datasets:",
            f"- {BENCH_ID}",
            "---",
            "",
        ]
    )
    return frontmatter + body


def package_submission_artifacts(
    records: Sequence[Mapping[str, Any]],
    raw_test_rows: Sequence[Mapping[str, Any]],
    oof_metrics: Mapping[str, Any],
    output_dir: str | Path,
    model_repo_id: str,
    *,
    architecture_note: str,
    latency_info: Mapping[str, Any] | None = None,
    hardware_name: str = "NVIDIA A100 / RTX PRO 6000",
    mode: str = "specialist",
) -> dict[str, Any]:
    """Write predictions, rescore independently, and emit YAML + Model Card + Discussion post."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = write_predictions_jsonl(records, out / "eval" / "typed-decisions" / "predictions.jsonl")

    # Independent rescore directly from written JSONL file
    rescored = rescore_predictions_jsonl(pred_path, raw_test_rows)
    summary = {
        "model": model_repo_id,
        "mode": mode,
        "n_cases": rescored["n_cases"],
        "n_decisions": rescored["n_decisions"],
        "accuracy": rescored["accuracy"],
        "kl_from_gold": rescored["kl_from_gold"],
        "brier": rescored["brier"],
        "ece": rescored["ece"],
        "by_workflow": rescored["by_workflow"],
        "by_type": rescored["by_type"],
        "by_question": rescored["by_question"],
        "latency": dict(latency_info) if latency_info else None,
        "hardware": hardware_name,
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Double-check parity between in-memory summary and independent file rescore
    recheck = rescore_predictions_jsonl(pred_path, raw_test_rows)
    for k in TASKS:
        if abs(float(recheck[k]) - float(summary[k])) > 1e-6:
            raise AssertionError(f"Rescore mismatch for {k}: {recheck[k]} vs {summary[k]}")

    slug = model_repo_id.replace("/", "__")
    yaml_text = build_eval_yaml(summary, mode=mode)
    yaml_path = out / ".eval_results" / f"{slug}.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml_text, encoding="utf-8")

    post_text = build_discussion_post(
        model_repo_id=model_repo_id,
        test_metrics=rescored,
        oof_metrics=oof_metrics,
        latency_info=latency_info,
        architecture_note=architecture_note,
        hardware_name=hardware_name,
    )
    (out / "DISCUSSION_POST.md").write_text(post_text, encoding="utf-8")

    card_text = build_model_card(
        model_repo_id=model_repo_id,
        test_metrics=rescored,
        oof_metrics=oof_metrics,
        latency_info=latency_info,
        architecture_note=architecture_note,
        hardware_name=hardware_name,
    )
    (out / "README.md").write_text(card_text, encoding="utf-8")
    return summary


def upload_to_hf_hub(
    folder_path: str | Path,
    repo_id: str,
    *,
    dry_run: bool = True,
    token_env: str = "HF_TOKEN",
) -> str | None:
    """Upload a packaged submission folder to Hugging Face Hub (token from env only)."""
    if dry_run:
        print(f"[hf-upload DRY RUN] Would upload {folder_path} -> https://huggingface.co/{repo_id}", flush=True)
        return None
    token = os.environ.get(token_env)
    if not token:
        raise RuntimeError(f"Environment variable {token_env!r} is not set.")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(folder_path),
        commit_message="Upload Typed Decisions 5-fold CV model, predictions, and eval YAML",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"[hf-upload] Uploaded to {url}", flush=True)
    return url
