"""Exact replica of LocalLLaMA/typed-decisions official scoring + bootstrap CIs."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


def score_one(pred: Mapping[str, Any], gold: Mapping[str, Any]) -> tuple[bool, float, float, float, dict[str, float]]:
    """Score a single decision identically to `bench/score_with_jobs.py`."""
    opts = list(gold["probabilities"].keys())
    g = [float(gold["probabilities"][o]) for o in opts]
    raw_probs = pred.get("probabilities", {})
    if gold["type"] == "noul":  # engines report yes/no; gold uses true/false
        raw_probs = {
            {"yes": "true", "no": "false"}.get(k, k): v
            for k, v in raw_probs.items()
        }
    p = [float(raw_probs.get(o, 0.0)) for o in opts]
    s = sum(p)
    p = [v / s for v in p] if s > 0 else [1.0 / len(opts)] * len(opts)
    am_p = p.index(max(p))
    am_g = g.index(max(g))
    kl = sum(gi * math.log(gi / max(pi, 1e-9)) for gi, pi in zip(g, p) if gi > 0)
    brier = sum((pi - gi) ** 2 for pi, gi in zip(p, g))
    return am_p == am_g, kl, brier, max(p), dict(zip(opts, p))


def compute_ece(accs: Iterable[bool | int | float], confs: Iterable[float], n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error matching `bench/score_with_jobs.py`."""
    accs_l = [int(bool(a)) for a in accs]
    confs_l = list(confs)
    n = len(accs_l)
    if n == 0:
        return 0.0
    bin_hits = [0] * n_bins
    bin_total = [0] * n_bins
    bin_conf = [0.0] * n_bins
    for ok, conf in zip(accs_l, confs_l):
        b = min(max(int(conf * n_bins), 0), n_bins - 1)
        bin_total[b] += 1
        bin_hits[b] += ok
        bin_conf[b] += conf
    ece = 0.0
    for b in range(n_bins):
        if bin_total[b]:
            ece += (bin_total[b] / n) * abs(bin_hits[b] / bin_total[b] - bin_conf[b] / bin_total[b])
    return ece


def _summarize_bucket(accs: list[bool], kls: list[float], briers: list[float], confs: list[float]) -> dict[str, Any]:
    n = len(accs)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "kl_from_gold": 0.0, "brier": 0.0, "ece": 0.0}
    return {
        "n": n,
        "accuracy": sum(accs) / n,
        "kl_from_gold": sum(kls) / n,
        "brier": sum(briers) / n,
        "ece": compute_ece(accs, confs, n_bins=10),
    }


def evaluate_predictions(
    records: Iterable[Mapping[str, Any]],
    gold_lookup: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute overall, per-workflow, per-type, and per-question metrics."""
    pred_map: dict[tuple[str, str], Mapping[str, Any]] = {}
    for rec in records:
        key = (str(rec["id"]), str(rec["question"]))
        pred_map[key] = rec

    all_accs: list[bool] = []
    all_kls: list[float] = []
    all_briers: list[float] = []
    all_confs: list[float] = []
    case_ids: set[str] = set()

    by_wf: dict[str, tuple[list[bool], list[float], list[float], list[float]]] = defaultdict(
        lambda: ([], [], [], [])
    )
    by_type: dict[str, tuple[list[bool], list[float], list[float], list[float]]] = defaultdict(
        lambda: ([], [], [], [])
    )
    by_q: dict[str, tuple[list[bool], list[float], list[float], list[float]]] = defaultdict(
        lambda: ([], [], [], [])
    )

    for (cid, qid), gq in gold_lookup.items():
        case_ids.add(cid)
        pred = pred_map.get((cid, qid), {"probabilities": {}})
        wf = str(gq.get("workflow") or pred.get("workflow") or "unknown")
        qtype = str(gq["type"])
        ok, kl, brier, conf, _ = score_one(pred, gq)

        all_accs.append(ok)
        all_kls.append(kl)
        all_briers.append(brier)
        all_confs.append(conf)

        for bucket_dict, bkey in ((by_wf, wf), (by_type, qtype), (by_q, f"{wf}/{qid}")):
            a, k, b, c = bucket_dict[bkey]
            a.append(ok)
            k.append(kl)
            b.append(brier)
            c.append(conf)

    overall = _summarize_bucket(all_accs, all_kls, all_briers, all_confs)
    return {
        "n_cases": len(case_ids),
        "n_decisions": overall["n"],
        "accuracy": overall["accuracy"],
        "kl_from_gold": overall["kl_from_gold"],
        "brier": overall["brier"],
        "ece": overall["ece"],
        "by_workflow": {k: _summarize_bucket(*v) for k, v in sorted(by_wf.items())},
        "by_type": {k: _summarize_bucket(*v) for k, v in sorted(by_type.items())},
        "by_question": {k: _summarize_bucket(*v) for k, v in sorted(by_q.items())},
    }


def build_gold_lookup_from_rows(rows: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Build `(case_id, question_id) -> gold_entry` lookup from HF dataset rows."""
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in rows:
        cid = str(raw["id"])
        wf = str(raw["workflow"])
        gold_obj = json.loads(raw["gold"]) if isinstance(raw["gold"], str) else raw["gold"]
        for qid, gq in gold_obj.items():
            entry = dict(gq)
            entry["workflow"] = wf
            lookup[(cid, qid)] = entry
    return lookup


def rescore_predictions_jsonl(
    jsonl_path: str | Path,
    dataset_rows: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Independently rescore a `predictions.jsonl` file using exact official logic."""
    records: list[dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    gold_lookup = build_gold_lookup_from_rows(dataset_rows)
    return evaluate_predictions(records, gold_lookup)


def paired_case_bootstrap(
    records_a: Iterable[Mapping[str, Any]],
    records_b: Iterable[Mapping[str, Any]],
    gold_lookup: Mapping[tuple[str, str], Mapping[str, Any]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Paired case-level bootstrap 95% CIs for (model_a - model_b) deltas.

    Positive `accuracy` delta means A beats B; negative `kl_from_gold`/`brier`
    delta means A beats B.
    """
    map_a = {(str(r["id"]), str(r["question"])): r for r in records_a}
    map_b = {(str(r["id"]), str(r["question"])): r for r in records_b}

    case_scores: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for (cid, qid), gq in gold_lookup.items():
        ok_a, kl_a, br_a, _, _ = score_one(map_a.get((cid, qid), {"probabilities": {}}), gq)
        ok_b, kl_b, br_b, _, _ = score_one(map_b.get((cid, qid), {"probabilities": {}}), gq)
        case_scores[cid].append((float(ok_a) - float(ok_b), kl_a - kl_b, br_a - br_b))

    cids = sorted(case_scores.keys())
    if not cids:
        return {}
    mat = np.array(
        [[np.mean([x[0] for x in case_scores[c]]),
          np.mean([x[1] for x in case_scores[c]]),
          np.mean([x[2] for x in case_scores[c]])] for c in cids],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    n = len(cids)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = mat[idx].mean(axis=1)  # [n_boot, 3]
    point = mat.mean(axis=0)

    out: dict[str, dict[str, float]] = {}
    for col, name in enumerate(("accuracy_delta", "kl_delta", "brier_delta")):
        lo, hi = np.percentile(boot_means[:, col], [2.5, 97.5])
        out[name] = {
            "mean": float(point[col]),
            "ci95_lo": float(lo),
            "ci95_hi": float(hi),
        }
    return out
