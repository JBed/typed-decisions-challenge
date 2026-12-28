# Typed Decisions Challenge (`LocalLLaMA/typed-decisions`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JBed/typed-decisions-challenge/blob/main/typed_decisions_colab.ipynb)

Clean, leak-free **5-fold cross-validation** pipeline targeting the **Fitted on `train`** leaderboard of [`LocalLLaMA/typed-decisions`](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) (`400` test cases / `2,000` decisions across 4 workflows).

The pipeline produces **both**:
1. **Fast single-checkpoint candidate** — 5-fold LoRA weight soup (`average_lora_soup`) and optional full-`train` refit at the CV-locked median best epoch.
2. **2-family heterogeneous ensemble** — `jhu-clsp/ettin-encoder-400m` (bidirectional ModernBERT encoder, full `bf16` fine-tune) + `Qwen/Qwen3.5-4B` / `vllm-sr/d3-mini` / `Qwen/Qwen3.5-9B` (causal text trunk + LoRA), log-linearly blended and temperature-calibrated strictly via **nested 5-fold OOF CV**.

So you can compare OOF metrics side-by-side before touching `test` **exactly once**.

## Architecture

Single-pass shared-trunk encoding (**0 generated text tokens**):
- Canonical compact JSON `state` + all 5 typed `questions` and option `criteria` in one sequence (`<= 1,536` tokens; 100% of `train` cases fit without truncating any question or option).
- Exact character-offset readout spans extract per-option hidden states `h_opt [B, Q, C, D]` and per-question decision states `h_dec [B, Q, D]`.
- **`JointTypedDecisionHead`**:
  - **Unary `BilinearOptionPointer`**: LayerNorm + learned question-type embedding (`noul`/`choice`/`score`) + scaled dot-product + gated elementwise MLP. Option-order invariant and schema-general.
  - **Residual `CrossQuestionSetEncoder`**: 2-layer pre-norm permutation-equivariant Transformer over the 5 question summaries with a **zero-initialized residual** `delta_logits` to capture strong inter-question correlations (`action <-> needs_review`, `matches_order <-> discrepancy_severity <-> disposition`, etc.).
- **Train-time symmetry augmentations**: random question-order permutation + random option-order permutation for `choice`/`noul` (keeping `score` rubrics ordered), plus **2x forward/reverse Q-order TTA** at inference.

## Benchmark Hygiene Policy

- `load_test_cases()` raises `RuntimeError` unless explicitly called with `allow_test=True`.
- All architecture, loss, blending, and temperature-scaling decisions are locked strictly via **5-fold stratified CV on `train`** (`1,200` cases = `300` × 4 workflows).
- `test` (`400` cases / `2,000` decisions) is evaluated **once** at the end, independently rescored from `eval/typed-decisions/predictions.jsonl`, and exported to `.eval_results/<model>.yaml` matching `bench/submit_results.py`.

## Default Batch Sizing (A100 80GB / RTX PRO 6000 96GB)

Auto-detected by `typed_decisions.config.detect_gpu_profile()`:

| Backbone Family | `train_batch_size` | `grad_accum` | Effective BS | `eval_batch_size` |
| :--- | :---: | :---: | :---: | :---: |
| `jhu-clsp/ettin-encoder-400m` (400M) | 16 | 1 | 16 | 64 |
| `Qwen/Qwen3.5-4B` / `vllm-sr/d3-mini` (4B LoRA) | 8 | 2 | 16 | 32 |
| `Qwen/Qwen3.5-9B` (9B LoRA) | 4 | 4 | 16 | 16 |

On `< 70 GB` GPUs (e.g., L4 24GB), profiles automatically step down (`ettin`: 8×2 / eval 32; `4B`: 2×8 / eval 8).

## Directory Layout

```text
typed-decisions-challenge/
├── typed_decisions_colab.ipynb     # 4-stage Colab Pro notebook (A100 80GB / RTX PRO 6000)
├── pyproject.toml                  # Package metadata & optional [gpu] / [dev] extras
├── requirements.txt                # Colab-friendly pip requirements
├── typed_decisions/
│   ├── __init__.py                 # Public exports
│   ├── config.py                   # Dataclass configs, GPU auto-profiles, seeding
│   ├── metrics.py                  # Exact replica of bench/score_with_jobs.py + bootstrap CIs
│   ├── data.py                     # Strict train/test loaders, stratified folds, CaseTokenizer
│   ├── heads.py                    # BilinearOptionPointer + CrossQuestionSetEncoder residual head
│   ├── losses.py                   # Masked soft-target KL + Brier + optional ordinal MSE
│   ├── models.py                   # Unified encoder/causal text-trunk wrapper + LoRA soup merger
│   ├── trainer.py                  # 5-fold CV trainer, EMA, TTA, latency profiler, full refit
│   ├── calibration.py              # Nested-CV simplex blend & regularized temperature calibrator
│   └── submission.py               # Single-shot test eval, rescore check, YAML/ModelCard/HF upload
└── tests/
    └── test_typed_decisions.py     # Local CPU verification suite (official metric parity + real train EDA)
```

## Quick Start (Colab Pro)

Open [`typed_decisions_colab.ipynb`](https://colab.research.google.com/github/JBed/typed-decisions-challenge/blob/main/typed_decisions_colab.ipynb), select **A100 GPU (80GB)** or **RTX PRO 6000 (96GB)**, add `HF_TOKEN` to Colab Secrets, and run Stages 1–4. Keep `RUN_FINAL_TEST_ONCE = False` until you inspect OOF CV scores and pick your winner.

## Local CPU Verification

```bash
uv run --with torch --with numpy --with scipy --with scikit-learn --with pyarrow --with pandas --with datasets --with transformers --with tokenizers \
  python -m unittest discover -s tests -v
```
