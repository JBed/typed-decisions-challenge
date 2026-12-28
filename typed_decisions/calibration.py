"""Nested-CV simplex ensemble blending and regularized temperature calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

from .data import NormalizedCase, build_gold_lookup
from .metrics import evaluate_predictions
from .trainer import logits_store_to_records


def _log_softmax(vec: np.ndarray) -> np.ndarray:
    m = vec.max()
    ex = np.exp(vec - m)
    return (vec - m) - np.log(max(ex.sum(), 1e-12))


def _softmax(vec: np.ndarray) -> np.ndarray:
    return np.exp(_log_softmax(vec))


def _extract_aligned_arrays(
    model_names: Sequence[str],
    model_logits: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    cases: Sequence[NormalizedCase],
) -> tuple[list[np.ndarray], list[np.ndarray], list[str], list[str], list[int]]:
    """Flatten case decisions into aligned logit/gold vectors per decision."""
    logits_list: list[np.ndarray] = []  # each [M, K]
    gold_list: list[np.ndarray] = []    # each [K]
    wf_list: list[str] = []
    qtype_list: list[str] = []
    case_idx_list: list[int] = []

    for ci, c in enumerate(cases):
        if c.gold_probs is None:
            continue
        for q in c.questions:
            keys = q.option_keys
            m_mat = np.zeros((len(model_names), len(keys)), dtype=np.float64)
            for mi, mn in enumerate(model_names):
                l_dict = model_logits[mn][c.case_id][q.qid]
                m_mat[mi] = [float(l_dict[k]) for k in keys]
            g_vec = np.array([float(c.gold_probs[q.qid][k]) for k in keys], dtype=np.float64)
            logits_list.append(m_mat)
            gold_list.append(g_vec)
            wf_list.append(c.workflow)
            qtype_list.append(q.qtype)
            case_idx_list.append(ci)
    return logits_list, gold_list, wf_list, qtype_list, case_idx_list


def combine_decision_logits(
    m_mat: np.ndarray,
    weights: np.ndarray,
    mode: str = "log_linear",
) -> np.ndarray:
    """Combine `[M, K]` model logits into a single `[K]` log-prob vector."""
    if mode == "log_linear":
        # Geometric mean of probabilities (weighted average of log-probabilities)
        log_ps = np.stack([_log_softmax(m_mat[i]) for i in range(m_mat.shape[0])], axis=0)
        return np.tensordot(weights, log_ps, axes=(0, 0))
    if mode == "linear_prob":
        ps = np.stack([_softmax(m_mat[i]) for i in range(m_mat.shape[0])], axis=0)
        mixed = np.tensordot(weights, ps, axes=(0, 0))
        return np.log(np.clip(mixed, 1e-12, 1.0))
    raise ValueError(f"Unknown blend mode: {mode}")


def _fit_simplex_weights(
    logits_list: Sequence[np.ndarray],
    gold_list: Sequence[np.ndarray],
    indices: Sequence[int],
    mode: str,
    brier_reg: float = 0.0,
) -> np.ndarray:
    m = logits_list[0].shape[0]
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    def objective(theta: np.ndarray) -> float:
        w = _softmax(theta)
        total = 0.0
        for idx in indices:
            z = combine_decision_logits(logits_list[idx], w, mode=mode)
            log_p = _log_softmax(z)
            g = gold_list[idx]
            mask = g > 0
            kl = float(np.sum(g[mask] * (np.log(np.clip(g[mask], 1e-12, 1.0)) - log_p[mask])))
            total += kl
            if brier_reg > 0:
                p = np.exp(log_p)
                total += brier_reg * float(np.sum((p - g) ** 2))
        return total / max(len(indices), 1)

    res = minimize(objective, x0=np.zeros(m), method="BFGS")
    return _softmax(res.x)


def _fit_temperature_group(
    z_list: Sequence[np.ndarray],
    gold_list: Sequence[np.ndarray],
    indices: Sequence[int],
    l2_reg: float = 0.0,
) -> float:
    if not indices:
        return 1.0

    def obj(log_t_arr: np.ndarray) -> float:
        log_t = float(np.clip(log_t_arr[0], -1.5, 1.5))
        t = float(np.exp(log_t))
        total = 0.0
        for idx in indices:
            log_p = _log_softmax(z_list[idx] / t)
            g = gold_list[idx]
            mask = g > 0
            total += float(np.sum(g[mask] * (np.log(np.clip(g[mask], 1e-12, 1.0)) - log_p[mask])))
        return total / len(indices) + l2_reg * (log_t ** 2)

    res = minimize(obj, x0=np.array([0.0]), method="BFGS")
    return float(np.exp(np.clip(res.x[0], -1.5, 1.5)))


def _fit_temperatures(
    z_list: Sequence[np.ndarray],
    gold_list: Sequence[np.ndarray],
    wf_list: Sequence[str],
    qtype_list: Sequence[str],
    indices: Sequence[int],
    tier: str,
) -> dict[str, float]:
    if tier == "none":
        return {"global": 1.0}
    if tier == "global":
        return {"global": _fit_temperature_group(z_list, gold_list, indices, l2_reg=1e-3)}
    if tier == "per_type":
        temps: dict[str, float] = {}
        for qt in sorted(set(qtype_list[i] for i in indices)):
            sub = [i for i in indices if qtype_list[i] == qt]
            temps[qt] = _fit_temperature_group(z_list, gold_list, sub, l2_reg=5e-3)
        return temps
    if tier == "per_workflow_type":
        temps = {}
        for wf in sorted(set(wf_list[i] for i in indices)):
            for qt in sorted(set(qtype_list[i] for i in indices if wf_list[i] == wf)):
                sub = [i for i in indices if wf_list[i] == wf and qtype_list[i] == qt]
                temps[f"{wf}/{qt}"] = _fit_temperature_group(z_list, gold_list, sub, l2_reg=2e-2)
        return temps
    raise ValueError(f"Unknown calibration tier: {tier}")


def _lookup_temp(temps: Mapping[str, float], wf: str, qtype: str, tier: str) -> float:
    if tier == "none":
        return 1.0
    if tier == "global":
        return float(temps.get("global", 1.0))
    if tier == "per_type":
        return float(temps.get(qtype, 1.0))
    return float(temps.get(f"{wf}/{qtype}", 1.0))


def apply_calibration_bundle(
    model_logits: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    cases: Sequence[NormalizedCase],
    bundle: Mapping[str, Any],
) -> tuple[dict[str, dict[str, dict[str, float]]], list[dict[str, Any]]]:
    """Apply a fitted ensemble + temperature bundle to raw per-model logits."""
    model_names: list[str] = list(bundle["model_names"])
    weights = np.array([float(bundle["weights"][m]) for m in model_names], dtype=np.float64)
    mode = str(bundle["blend_mode"])
    tier = str(bundle["calibration_tier"])
    temps: dict[str, float] = dict(bundle["temperatures"])

    out_logits: dict[str, dict[str, dict[str, float]]] = {}
    for c in cases:
        out_logits[c.case_id] = {}
        for q in c.questions:
            keys = q.option_keys
            m_mat = np.zeros((len(model_names), len(keys)), dtype=np.float64)
            for mi, mn in enumerate(model_names):
                l_dict = model_logits[mn][c.case_id][q.qid]
                m_mat[mi] = [float(l_dict[k]) for k in keys]
            z = combine_decision_logits(m_mat, weights, mode=mode)
            t = _lookup_temp(temps, c.workflow, q.qtype, tier)
            z_cal = z / max(t, 1e-6)
            out_logits[c.case_id][q.qid] = {k: float(v) for k, v in zip(keys, z_cal)}

    records = logits_store_to_records(out_logits, cases)
    return out_logits, records


def fit_ensemble_and_calibration_nested_cv(
    model_oof_logits: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    cases: Sequence[NormalizedCase],
    folds: Sequence[int],
    *,
    modes: Sequence[str] = ("log_linear", "linear_prob"),
    tiers: Sequence[str] = ("none", "global", "per_type", "per_workflow_type"),
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Select blend mode and temperature calibration tier strictly via nested 5-fold CV."""
    model_names = list(model_oof_logits.keys())
    if not model_names:
        raise ValueError("model_oof_logits must contain at least one model")

    gold_lookup = build_gold_lookup(cases)
    individual_metrics: dict[str, dict[str, Any]] = {}
    for mn in model_names:
        recs = logits_store_to_records(model_oof_logits[mn], cases)
        individual_metrics[mn] = evaluate_predictions(recs, gold_lookup)

    logits_list, gold_list, wf_list, qtype_list, case_idx_list = _extract_aligned_arrays(
        model_names, model_oof_logits, cases
    )
    dec_folds = [folds[ci] for ci in case_idx_list]
    unique_folds = sorted(set(folds))
    all_idx = list(range(len(logits_list)))

    active_modes = list(modes) if len(model_names) > 1 else ["log_linear"]
    candidates: list[dict[str, Any]] = []
    best_cand: dict[str, Any] | None = None

    for mode in active_modes:
        for tier in tiers:
            nested_logits: dict[str, dict[str, dict[str, float]]] = {c.case_id: {} for c in cases}
            for f_val in unique_folds:
                tr_idx = [i for i, f in enumerate(dec_folds) if f != f_val]
                va_idx = [i for i, f in enumerate(dec_folds) if f == f_val]
                w_fold = _fit_simplex_weights(logits_list, gold_list, tr_idx, mode=mode)
                z_tr = [combine_decision_logits(logits_list[i], w_fold, mode=mode) for i in range(len(logits_list))]
                temps_fold = _fit_temperatures(z_tr, gold_list, wf_list, qtype_list, tr_idx, tier=tier)

                for i in va_idx:
                    pass  # filled cleanly below per case

                # Populate nested OOF for held-out fold cases
                val_cases_set = {c.case_id for c, f in zip(cases, folds) if f == f_val}
                for c in cases:
                    if c.case_id not in val_cases_set:
                        continue
                    for q in c.questions:
                        keys = q.option_keys
                        m_mat = np.zeros((len(model_names), len(keys)), dtype=np.float64)
                        for mi, mn in enumerate(model_names):
                            l_dict = model_oof_logits[mn][c.case_id][q.qid]
                            m_mat[mi] = [float(l_dict[k]) for k in keys]
                        z = combine_decision_logits(m_mat, w_fold, mode=mode)
                        t = _lookup_temp(temps_fold, c.workflow, q.qtype, tier)
                        nested_logits[c.case_id][q.qid] = {k: float(v) for k, v in zip(keys, z / max(t, 1e-6))}

            nested_recs = logits_store_to_records(nested_logits, cases)
            nested_metrics = evaluate_predictions(nested_recs, gold_lookup)
            entry = {
                "blend_mode": mode,
                "calibration_tier": tier,
                "nested_oof_metrics": nested_metrics,
            }
            candidates.append(entry)
            if best_cand is None or nested_metrics["kl_from_gold"] < best_cand["nested_oof_metrics"]["kl_from_gold"]:
                best_cand = entry

    assert best_cand is not None
    # Refit winning combiner & temperatures on all 1,200 OOF decisions
    win_mode = best_cand["blend_mode"]
    win_tier = best_cand["calibration_tier"]
    final_w = _fit_simplex_weights(logits_list, gold_list, all_idx, mode=win_mode)
    z_all = [combine_decision_logits(logits_list[i], final_w, mode=win_mode) for i in all_idx]
    final_temps = _fit_temperatures(z_all, gold_list, wf_list, qtype_list, all_idx, tier=win_tier)

    bundle = {
        "model_names": model_names,
        "blend_mode": win_mode,
        "calibration_tier": win_tier,
        "weights": {mn: float(w) for mn, w in zip(model_names, final_w)},
        "temperatures": final_temps,
        "nested_oof_metrics": best_cand["nested_oof_metrics"],
        "individual_oof_metrics": individual_metrics,
        "all_candidates": [
            {
                "blend_mode": c["blend_mode"],
                "calibration_tier": c["calibration_tier"],
                "accuracy": c["nested_oof_metrics"]["accuracy"],
                "kl_from_gold": c["nested_oof_metrics"]["kl_from_gold"],
                "brier": c["nested_oof_metrics"]["brier"],
                "ece": c["nested_oof_metrics"]["ece"],
            }
            for c in candidates
        ],
    }

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle
