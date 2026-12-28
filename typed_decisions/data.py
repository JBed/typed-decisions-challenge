"""Strict train/test dataset loaders, stratified 5-fold splits, and span-aligned CaseTokenizer."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset

QTYPE_TO_ID: dict[str, int] = {"noul": 0, "choice": 1, "score": 2}
ID_TO_QTYPE: dict[int, str] = {v: k for k, v in QTYPE_TO_ID.items()}

PRIMARY_STRATIFY_QUESTION: dict[str, str] = {
    "agent_trace_observability": "action",
    "customer_service": "action",
    "invoice_processing": "disposition",
    "security_incidents": "disposition",
}

DEFAULT_NOUL_CRITERIA: dict[str, str] = {
    "false": "The statement is false or does not apply.",
    "true": "The statement is true and applies.",
}

MAX_QUESTIONS = 5
MAX_OPTIONS = 5


@dataclass(frozen=True)
class NormalizedQuestion:
    qid: str
    qtype: str  # "noul" | "choice" | "score"
    instructions: str
    option_keys: tuple[str, ...]
    option_descriptions: tuple[str, ...]


@dataclass(frozen=True)
class NormalizedCase:
    case_id: str
    workflow: str
    state_dict: dict[str, Any]
    questions: tuple[NormalizedQuestion, ...]
    gold_probs: dict[str, dict[str, float]] | None = None
    gold_meta: dict[str, dict[str, Any]] | None = None


def parse_case_row(row: Mapping[str, Any], include_gold: bool = True) -> NormalizedCase:
    """Parse a raw HF dataset row into a canonical `NormalizedCase`."""
    state_obj = json.loads(row["state"]) if isinstance(row["state"], str) else dict(row["state"])
    questions_obj = json.loads(row["questions"]) if isinstance(row["questions"], str) else dict(row["questions"])
    gold_obj = None
    if include_gold and row.get("gold") is not None:
        gold_obj = json.loads(row["gold"]) if isinstance(row["gold"], str) else dict(row["gold"])

    norm_questions: list[NormalizedQuestion] = []
    norm_gold: dict[str, dict[str, float]] | None = {} if gold_obj is not None else None

    for qid in sorted(questions_obj.keys()):
        q = questions_obj[qid]
        qtype = str(q["type"])
        if qtype not in QTYPE_TO_ID:
            raise ValueError(f"Unsupported question type {qtype!r} in {row.get('id')}/{qid}")
        instructions = str(q.get("instructions", "")).strip()
        crit = q.get("criteria")

        if qtype == "choice":
            if not isinstance(crit, dict) or not crit:
                raise ValueError(f"Choice question {qid} missing dict criteria")
            keys = tuple(sorted(str(k) for k in crit.keys()))
            descs = tuple(str(crit[k]).strip() for k in keys)
        elif qtype == "score":
            if not isinstance(crit, list) or not crit:
                raise ValueError(f"Score question {qid} missing list criteria")
            keys = tuple(str(i) for i in range(len(crit)))
            descs = tuple(str(v).strip() for v in crit)
        else:  # noul
            if crit is None:
                keys = ("false", "true")
                descs = (DEFAULT_NOUL_CRITERIA["false"], DEFAULT_NOUL_CRITERIA["true"])
            elif isinstance(crit, dict):
                keys = ("false", "true")
                descs = (
                    str(crit.get("false", DEFAULT_NOUL_CRITERIA["false"])).strip(),
                    str(crit.get("true", DEFAULT_NOUL_CRITERIA["true"])).strip(),
                )
            else:
                raise ValueError(f"Unexpected noul criteria type {type(crit).__name__} in {qid}")

        norm_questions.append(
            NormalizedQuestion(
                qid=str(qid),
                qtype=qtype,
                instructions=instructions,
                option_keys=keys,
                option_descriptions=descs,
            )
        )

        if gold_obj is not None and norm_gold is not None:
            gq = gold_obj[qid]
            raw_p = {str(k): float(v) for k, v in gq["probabilities"].items()}
            ordered = [raw_p.get(k, 0.0) for k in keys]
            s = sum(ordered)
            if s <= 0:
                ordered = [1.0 / len(keys)] * len(keys)
            else:
                ordered = [v / s for v in ordered]
            norm_gold[str(qid)] = dict(zip(keys, ordered))

    return NormalizedCase(
        case_id=str(row["id"]),
        workflow=str(row["workflow"]),
        state_dict=state_obj,
        questions=tuple(norm_questions),
        gold_probs=norm_gold,
        gold_meta=gold_obj,
    )


def build_gold_lookup(cases: Sequence[NormalizedCase]) -> dict[tuple[str, str], dict[str, Any]]:
    """Build `(case_id, qid) -> gold_dict` compatible with `metrics.evaluate_predictions`."""
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for c in cases:
        if c.gold_probs is None:
            continue
        for q in c.questions:
            lookup[(c.case_id, q.qid)] = {
                "type": q.qtype,
                "workflow": c.workflow,
                "probabilities": dict(c.gold_probs[q.qid]),
            }
    return lookup


def load_train_cases(
    dataset_name: str = "LocalLLaMA/typed-decisions",
    dataset_config: str = "all",
    cache_dir: str | None = None,
) -> list[NormalizedCase]:
    """Load ONLY the official `train` split (1,200 cases)."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name, dataset_config, split="train", cache_dir=cache_dir)
    return [parse_case_row(row, include_gold=True) for row in ds]


def load_test_cases(
    *,
    allow_test: bool = False,
    dataset_name: str = "LocalLLaMA/typed-decisions",
    dataset_config: str = "all",
    cache_dir: str | None = None,
) -> tuple[list[NormalizedCase], list[dict[str, Any]]]:
    """Load the official `test` split (400 cases). Explicitly gated to prevent leakage."""
    if not allow_test:
        raise RuntimeError(
            "Refusing to load the test split without allow_test=True. "
            "All tuning, model selection, blending, and calibration must use train OOF CV only."
        )
    from datasets import load_dataset

    ds = load_dataset(dataset_name, dataset_config, split="test", cache_dir=cache_dir)
    raw_rows = [dict(row) for row in ds]
    cases = [parse_case_row(row, include_gold=True) for row in raw_rows]
    return cases, raw_rows


def make_stratified_folds(
    cases: Sequence[NormalizedCase],
    n_splits: int = 5,
    seed: int = 42,
) -> list[int]:
    """Return deterministic fold index (0..n_splits-1) for each case.

    Stratifies jointly on `(workflow, hardest_multiclass_label)` while collapsing
    ultra-rare strata (< n_splits) into their workflow bucket so StratifiedKFold
    always stays balanced across all 4 workflows.
    """
    raw_labels: list[str] = []
    for c in cases:
        pq = PRIMARY_STRATIFY_QUESTION.get(c.workflow, c.questions[0].qid)
        if c.gold_probs is not None and pq in c.gold_probs:
            probs = c.gold_probs[pq]
            top_lbl = max(probs.items(), key=lambda kv: kv[1])[0]
            raw_labels.append(f"{c.workflow}__{top_lbl}")
        else:
            raw_labels.append(c.workflow)

    counts: dict[str, int] = {}
    for lbl in raw_labels:
        counts[lbl] = counts.get(lbl, 0) + 1

    safe_labels = [
        lbl if counts[lbl] >= n_splits else f"{cases[i].workflow}__rare"
        for i, lbl in enumerate(raw_labels)
    ]
    safe_counts: dict[str, int] = {}
    for lbl in safe_labels:
        safe_counts[lbl] = safe_counts.get(lbl, 0) + 1
    final_labels = [
        lbl if safe_counts[lbl] >= n_splits else cases[i].workflow
        for i, lbl in enumerate(safe_labels)
    ]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [-1] * len(cases)
    for fold_idx, (_, val_idx) in enumerate(skf.split(np.zeros(len(cases)), final_labels)):
        for i in val_idx:
            folds[int(i)] = fold_idx
    if any(f < 0 for f in folds):
        raise RuntimeError("Failed to assign all cases to a fold")
    return folds


def _find_token_index_for_char(
    offsets: Sequence[tuple[int, int]],
    char_end: int,
    fallback_max: int,
) -> int:
    """Return the last token index overlapping or preceding `char_end` (exclusive)."""
    target = max(char_end - 1, 0)
    best = 0
    for idx, (s, e) in enumerate(offsets):
        if s == 0 and e == 0:
            # special token (CLS/SEP/BOS/EOS)
            continue
        if s <= target:
            best = idx
        if s <= target < e:
            return idx
    return min(best, fallback_max)


def _compact_state_json(state_dict: dict[str, Any], max_chars: int | None = None) -> str:
    txt = json.dumps(state_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if max_chars is not None and len(txt) > max_chars:
        half = max((max_chars - 15) // 2, 16)
        txt = txt[:half] + " ...[cut]... " + txt[-half:]
    return txt


def build_case_prompt(
    case: NormalizedCase,
    *,
    q_order: Sequence[int] | None = None,
    opt_orders: Sequence[Sequence[int]] | None = None,
    state_max_chars: int | None = None,
) -> tuple[str, list[int], list[list[int]], list[str], list[list[str]]]:
    """Render single-pass prompt and exact character-end positions for readout spans.

    Returns:
      prompt_text,
      dec_char_ends[q],
      opt_char_ends[q][c],
      ordered_qids[q],
      ordered_opt_keys[q][c]
    """
    n_q = len(case.questions)
    if q_order is None:
        q_order = list(range(n_q))
    if opt_orders is None:
        opt_orders = [list(range(len(case.questions[qi].option_keys))) for qi in q_order]

    parts: list[str] = []
    cursor = 0

    def append(s: str) -> int:
        nonlocal cursor
        parts.append(s)
        cursor += len(s)
        return cursor

    state_str = _compact_state_json(case.state_dict, max_chars=state_max_chars)
    append(f"Workflow: {case.workflow}\n")
    append(f"State: {state_str}\n")
    append("Questions:\n")

    dec_char_ends: list[int] = []
    opt_char_ends: list[list[int]] = []
    ordered_qids: list[str] = []
    ordered_opt_keys: list[list[str]] = []

    for pos_idx, qi in enumerate(q_order):
        q = case.questions[qi]
        oo = list(opt_orders[pos_idx])
        ordered_qids.append(q.qid)
        append(f"\n[Q{pos_idx + 1}] {q.qid} ({q.qtype}): {q.instructions}\n")

        q_opt_ends: list[int] = []
        q_opt_keys: list[str] = []
        for oi in oo:
            ok = q.option_keys[oi]
            od = q.option_descriptions[oi]
            q_opt_keys.append(ok)
            end_pos = append(f"- {ok}: {od}")
            q_opt_ends.append(end_pos)
            append("\n")

        dec_end = append(f"Decision [{q.qid}]:")
        append("\n")

        opt_char_ends.append(q_opt_ends)
        opt_keys_copy = list(q_opt_keys)
        ordered_opt_keys.append(opt_keys_copy)
        dec_char_ends.append(dec_end)

    return "".join(parts), dec_char_ends, opt_char_ends, ordered_qids, ordered_opt_keys


class CaseTokenizer:
    """Single-pass tokenizer tracking exact option and decision readout token indices."""

    def __init__(self, tokenizer: Any, max_length: int = 1536):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_fast = bool(getattr(tokenizer, "is_fast", False))
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.pad_token_id = 0

    def encode_case(
        self,
        case: NormalizedCase,
        *,
        permute_questions: bool = False,
        permute_options: bool = False,
        reverse_questions: bool = False,
        rng: random.Random | None = None,
    ) -> dict[str, Any]:
        rng_obj = rng or random
        n_q = len(case.questions)
        q_order = list(range(n_q))
        if reverse_questions:
            q_order.reverse()
        elif permute_questions:
            rng_obj.shuffle(q_order)

        opt_orders: list[list[int]] = []
        for qi in q_order:
            q = case.questions[qi]
            oo = list(range(len(q.option_keys)))
            # Keep ordinal score rubrics in ascending order; shuffle choice & noul
            if permute_options and q.qtype in ("choice", "noul"):
                rng_obj.shuffle(oo)
            opt_orders.append(oo)

        # Preserve 100% of questions/options; shrink ONLY middle of state if needed
        state_max_chars: int | None = None
        for _ in range(6):
            prompt, dec_chars, opt_chars, qids, opt_keys = build_case_prompt(
                case,
                q_order=q_order,
                opt_orders=opt_orders,
                state_max_chars=state_max_chars,
            )
            if self.is_fast:
                enc = self.tokenizer(
                    prompt,
                    add_special_tokens=True,
                    truncation=False,
                    return_offsets_mapping=True,
                )
                input_ids = enc["input_ids"]
                offsets = enc["offset_mapping"]
            else:
                enc = self.tokenizer(prompt, add_special_tokens=True, truncation=False)
                input_ids = enc["input_ids"]
                offsets = None

            if len(input_ids) <= self.max_length:
                break

            cur_state_len = len(_compact_state_json(case.state_dict, max_chars=state_max_chars))
            if cur_state_len <= 128:
                break
            state_max_chars = max(int(cur_state_len * 0.65), 128)

        # Final hard safety cap (should never trigger for Typed Decisions at max_length=1536)
        seq_len = min(len(input_ids), self.max_length)
        input_ids = input_ids[:seq_len]
        last_valid = max(seq_len - 1, 0)

        if offsets is not None:
            offsets = offsets[:seq_len]
            dec_pos = [_find_token_index_for_char(offsets, ce, last_valid) for ce in dec_chars]
            opt_pos = [
                [_find_token_index_for_char(offsets, ce, last_valid) for ce in q_ce]
                for q_ce in opt_chars
            ]
        else:
            # Deterministic prefix-length fallback for non-fast tokenizers
            dec_pos = [
                min(max(len(self.tokenizer(prompt[:ce], add_special_tokens=True)["input_ids"]) - 1, 0), last_valid)
                for ce in dec_chars
            ]
            opt_pos = [
                [
                    min(max(len(self.tokenizer(prompt[:ce], add_special_tokens=True)["input_ids"]) - 1, 0), last_valid)
                    for ce in q_ce
                ]
                for q_ce in opt_chars
            ]

        q_type_ids = [QTYPE_TO_ID[case.questions[qi].qtype] for qi in q_order]
        gold_mat: list[list[float]] = []
        if case.gold_probs is not None:
            for qid, ok_list in zip(qids, opt_keys):
                gp = case.gold_probs[qid]
                gold_mat.append([float(gp[ok]) for ok in ok_list])
        else:
            for ok_list in opt_keys:
                gold_mat.append([0.0] * len(ok_list))

        return {
            "case_id": case.case_id,
            "workflow": case.workflow,
            "input_ids": input_ids,
            "dec_pos": dec_pos,
            "opt_pos": opt_pos,
            "q_type_ids": q_type_ids,
            "qids": qids,
            "opt_keys": opt_keys,
            "gold_probs": gold_mat,
        }


class TypedDecisionDataset(Dataset):
    def __init__(
        self,
        cases: Sequence[NormalizedCase],
        case_tokenizer: CaseTokenizer,
        *,
        permute_questions: bool = False,
        permute_options: bool = False,
        reverse_questions: bool = False,
        seed: int | None = None,
    ):
        self.cases = list(cases)
        self.case_tokenizer = case_tokenizer
        self.permute_questions = permute_questions
        self.permute_options = permute_options
        self.reverse_questions = reverse_questions
        self.seed = seed

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = None
        if self.seed is not None:
            rng = random.Random(self.seed * 100003 + idx)
        return self.case_tokenizer.encode_case(
            self.cases[idx],
            permute_questions=self.permute_questions,
            permute_options=self.permute_options,
            reverse_questions=self.reverse_questions,
            rng=rng,
        )


def make_collate_fn(pad_token_id: int):
    """Create a padding collate function for `TypedDecisionDataset`."""

    def collate_cases(batch: list[dict[str, Any]]) -> dict[str, Any]:
        bsz = len(batch)
        max_len = max(len(x["input_ids"]) for x in batch)
        max_q = max(len(x["qids"]) for x in batch)
        max_c = max(len(ok) for x in batch for ok in x["opt_keys"])

        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        dec_pos = torch.zeros((bsz, max_q), dtype=torch.long)
        opt_pos = torch.zeros((bsz, max_q, max_c), dtype=torch.long)
        q_type_ids = torch.zeros((bsz, max_q), dtype=torch.long)
        question_mask = torch.zeros((bsz, max_q), dtype=torch.bool)
        option_mask = torch.zeros((bsz, max_q, max_c), dtype=torch.bool)
        gold_probs = torch.zeros((bsz, max_q, max_c), dtype=torch.float32)

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :seq_len] = 1
            for q_idx, qid in enumerate(item["qids"]):
                question_mask[i, q_idx] = True
                dec_pos[i, q_idx] = item["dec_pos"][q_idx]
                q_type_ids[i, q_idx] = item["q_type_ids"][q_idx]
                n_c = len(item["opt_keys"][q_idx])
                option_mask[i, q_idx, :n_c] = True
                opt_pos[i, q_idx, :n_c] = torch.tensor(item["opt_pos"][q_idx], dtype=torch.long)
                gold_probs[i, q_idx, :n_c] = torch.tensor(item["gold_probs"][q_idx], dtype=torch.float32)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "dec_pos": dec_pos,
            "opt_pos": opt_pos,
            "q_type_ids": q_type_ids,
            "question_mask": question_mask,
            "option_mask": option_mask,
            "gold_probs": gold_probs,
            "case_ids": [x["case_id"] for x in batch],
            "workflows": [x["workflow"] for x in batch],
            "qids": [x["qids"] for x in batch],
            "opt_keys": [x["opt_keys"] for x in batch],
        }

    return collate_cases
