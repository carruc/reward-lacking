"""External and downstream DL empirics: calibration, entropy, error taxonomy, and shift analysis."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from diagnostics import CLASS_NAMES, CLASS_SHORT_NAMES, NUM_CLASSES
from eval.metrics import compute_classification_metrics


def normalize_probs(probs: np.ndarray) -> np.ndarray:
    """Safely convert probability-like matrix ``(N, C)`` into finite row-normalized float64 probabilities."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D probability array, got shape {arr.shape}.")
    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.clip(arr, 0.0, None)
    row_sums = arr.sum(axis=1, keepdims=True)
    uniform = np.full(arr.shape, 1.0 / max(1, arr.shape[1]), dtype=np.float64)
    return np.where(row_sums > 0.0, arr / np.maximum(row_sums, 1e-12), uniform)


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable row-wise softmax at temperature ``T > 0``."""
    temp = max(1e-4, float(temperature))
    arr = np.asarray(logits, dtype=np.float64) / temp
    arr = arr - np.max(arr, axis=1, keepdims=True)
    exp = np.exp(arr)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def compute_sample_arrays(
    probs: np.ndarray,
    logits: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-sample predictions, confidence, top-2 margin, Shannon entropy, and perplexity."""
    p = normalize_probs(probs)
    n_classes = p.shape[1]
    pred = p.argmax(axis=1).astype(np.int64)
    confidence = p.max(axis=1)

    if n_classes >= 2:
        part = np.partition(p, -2, axis=1)
        top2 = part[:, -2]
        top2_margin = np.clip(confidence - top2, 0.0, 1.0)
    else:
        top2_margin = np.ones_like(confidence)

    p_clipped = np.clip(p, 1e-12, 1.0)
    entropy = -np.sum(p * np.log(p_clipped), axis=1)
    entropy = np.clip(entropy, 0.0, None)
    max_ent = math.log(max(2, n_classes))
    norm_entropy = np.clip(entropy / max_ent, 0.0, 1.0)
    effective_classes = np.exp(entropy)

    out: dict[str, np.ndarray] = {
        "probs": p,
        "pred": pred,
        "confidence": confidence,
        "top2_margin": top2_margin,
        "entropy": entropy,
        "norm_entropy": norm_entropy,
        "effective_classes": effective_classes,
    }

    if logits is not None:
        lg = np.asarray(logits, dtype=np.float64)
        out["logit_norm"] = np.linalg.norm(lg, axis=1)
        out["logit_max"] = lg.max(axis=1)
        out["logit_std"] = lg.std(axis=1)

    return out


def _summary_quantiles(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "p10": 0.0, "p90": 0.0}
    return {
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "p10": round(float(np.percentile(arr, 10)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
    }


def make_histogram(
    values: np.ndarray,
    lo: float = 0.0,
    hi: float = 1.0,
    bins: int = 20,
) -> dict[str, list[float] | list[int]]:
    """Compute fixed-range histogram returning bin edges, counts, and normalized density."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if hi <= lo:
        hi = lo + 1.0
    counts, edges = np.histogram(np.clip(arr, lo, hi), bins=bins, range=(lo, hi))
    total = int(counts.sum())
    width = float((hi - lo) / max(1, bins))
    density = (counts / max(1, total) / max(width, 1e-12)).tolist() if total > 0 else [0.0] * len(counts)
    return {
        "edges": [round(float(x), 6) for x in edges.tolist()],
        "counts": [int(c) for c in counts.tolist()],
        "density": [round(float(d), 6) for d in density],
    }


def compute_distribution_stats(
    probs: np.ndarray,
    logits: np.ndarray | None = None,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Summarize label-free confidence, margin, entropy, and predicted class distributions."""
    arrays = compute_sample_arrays(probs, logits=logits)
    p = arrays["probs"]
    pred = arrays["pred"]
    conf = arrays["confidence"]
    margin = arrays["top2_margin"]
    ent = arrays["entropy"]
    norm_ent = arrays["norm_entropy"]
    eff_k = arrays["effective_classes"]

    n = max(1, len(p))
    pred_counts = np.bincount(pred, minlength=num_classes)
    pred_shares = pred_counts / float(n)
    mean_probs = p.mean(axis=0)

    per_pred_class_conf: list[float | None] = []
    per_pred_class_entropy: list[float | None] = []
    for c in range(num_classes):
        mask = pred == c
        if mask.any():
            per_pred_class_conf.append(round(float(conf[mask].mean()), 6))
            per_pred_class_entropy.append(round(float(ent[mask].mean()), 6))
        else:
            per_pred_class_conf.append(None)
            per_pred_class_entropy.append(None)

    summary: dict[str, Any] = {
        "n_samples": int(len(p)),
        "confidence": _summary_quantiles(conf),
        "top2_margin": _summary_quantiles(margin),
        "entropy": _summary_quantiles(ent),
        "norm_entropy": _summary_quantiles(norm_ent),
        "effective_classes": _summary_quantiles(eff_k),
        "histograms": {
            "confidence": make_histogram(conf, 0.0, 1.0, bins=20),
            "top2_margin": make_histogram(margin, 0.0, 1.0, bins=20),
            "norm_entropy": make_histogram(norm_ent, 0.0, 1.0, bins=20),
        },
        "pred_counts": [int(x) for x in pred_counts.tolist()],
        "pred_shares": [round(float(x), 6) for x in pred_shares.tolist()],
        "mean_probs": [round(float(x), 6) for x in mean_probs.tolist()],
        "per_pred_class_conf": per_pred_class_conf,
        "per_pred_class_entropy": per_pred_class_entropy,
    }
    if "logit_norm" in arrays:
        summary["logit_norm"] = _summary_quantiles(arrays["logit_norm"])
        summary["logit_std"] = _summary_quantiles(arrays["logit_std"])
    return summary


def _compute_reliability_bins(
    conf: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, float, float, list[dict[str, Any]]]:
    n = len(conf)
    if n == 0:
        return 0.0, 0.0, 0.0, []

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_list: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_c = float(conf[mask].mean())
            acc_b = float(correct[mask].mean())
            gap = abs(acc_b - mean_c)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
        else:
            mean_c = 0.5 * (lo + hi)
            acc_b = None
            gap = None
        bins_list.append(
            {
                "bin_lo": round(lo, 4),
                "bin_hi": round(hi, 4),
                "mean_conf": round(float(mean_c), 6),
                "accuracy": None if acc_b is None else round(float(acc_b), 6),
                "count": cnt,
                "gap": None if gap is None else round(float(gap), 6),
            }
        )

    order = np.argsort(conf, kind="mergesort")
    chunks = np.array_split(order, min(n_bins, n))
    adaptive_ece = 0.0
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        c_mean = float(conf[chunk].mean())
        a_mean = float(correct[chunk].mean())
        adaptive_ece += (len(chunk) / n) * abs(a_mean - c_mean)

    return float(ece), float(mce), float(adaptive_ece), bins_list


def _nll_from_probs(probs: np.ndarray, y_true: np.ndarray) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    idx = np.arange(n)
    p_true = np.clip(probs[idx, y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def _brier_from_probs(probs: np.ndarray, y_true: np.ndarray) -> float:
    n, c = probs.shape
    if n == 0:
        return 0.0
    onehot = np.zeros((n, c), dtype=np.float64)
    onehot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def fit_temperature_scaling(
    logits_or_logprobs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Fit scalar temperature ``T`` minimizing multi-class NLL via bounded Brent optimization."""
    scores = np.asarray(logits_or_logprobs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    probs_before = softmax_np(scores, temperature=1.0)
    nll_before = _nll_from_probs(probs_before, y)
    ece_before, _, _, _ = _compute_reliability_bins(
        probs_before.max(axis=1),
        (probs_before.argmax(axis=1) == y).astype(np.float64),
        n_bins=n_bins,
    )

    def _obj(temp: float) -> float:
        p = softmax_np(scores, temperature=temp)
        return _nll_from_probs(p, y)

    res = minimize_scalar(_obj, bounds=(0.05, 10.0), method="bounded", options={"xatol": 1e-4})
    opt_t = float(res.x) if res.success else 1.0
    scaled_probs = softmax_np(scores, temperature=opt_t)
    nll_after = _nll_from_probs(scaled_probs, y)
    ece_after, _, _, _ = _compute_reliability_bins(
        scaled_probs.max(axis=1),
        (scaled_probs.argmax(axis=1) == y).astype(np.float64),
        n_bins=n_bins,
    )
    return {
        "optimal_temperature": round(opt_t, 6),
        "nll_before": round(nll_before, 6),
        "nll_after": round(nll_after, 6),
        "ece_before": round(ece_before, 6),
        "ece_after": round(ece_after, 6),
        "scaled_probs": scaled_probs,
    }


def _fast_wf1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES) -> float:
    if len(y_true) == 0:
        return 0.0
    cm = np.bincount(y_true * num_classes + y_pred, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    tp = np.diag(cm).astype(np.float64)
    sup = cm.sum(axis=1).astype(np.float64)
    pred_cnt = cm.sum(axis=0).astype(np.float64)
    denom = tp + 0.5 * (pred_cnt - tp + sup - tp)
    f1 = np.where(denom > 0.0, tp / np.maximum(denom, 1e-12), 0.0)
    tot = sup.sum()
    return float((f1 * sup).sum() / tot) if tot > 0.0 else 0.0


def _compute_risk_coverage(
    order: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> tuple[list[dict[str, float | int]], float]:
    n = len(y_true)
    if n == 0:
        return [], 0.0
    coverages = [round(0.1 * i, 1) for i in range(1, 11)]
    curve: list[dict[str, float | int]] = []
    risks: list[float] = []
    covs: list[float] = []
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        idx = order[:k]
        acc = float(np.mean(y_pred[idx] == y_true[idx]))
        risk = 1.0 - acc
        wf1 = _fast_wf1(y_true[idx], y_pred[idx], num_classes=num_classes)
        curve.append(
            {
                "coverage": cov,
                "count": int(k),
                "accuracy": round(acc, 6),
                "weighted_f1": round(wf1, 6),
                "risk": round(risk, 6),
            }
        )
        risks.append(risk)
        covs.append(cov)
    aurc = float(np.trapezoid(risks, covs))
    return curve, aurc


def compute_calibration_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    logits: np.ndarray | None = None,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute ECE/MCE/Brier/NLL, temperature scaling, correct-vs-wrong stats, and risk-coverage."""
    y = np.asarray(y_true, dtype=np.int64)
    arrays = compute_sample_arrays(probs, logits=logits)
    p = arrays["probs"]
    pred = arrays["pred"]
    conf = arrays["confidence"]
    ent = arrays["entropy"]
    norm_ent = arrays["norm_entropy"]
    correct = (pred == y).astype(np.float64)

    nll = _nll_from_probs(p, y)
    brier = _brier_from_probs(p, y)
    ece, mce, adaptive_ece, raw_bins = _compute_reliability_bins(conf, correct, n_bins=n_bins)

    if logits is not None:
        temp_source = "logits"
        scores = np.asarray(logits, dtype=np.float64)
    else:
        temp_source = "log_probs"
        scores = np.log(np.clip(p, 1e-12, 1.0))

    temp_res = fit_temperature_scaling(scores, y, n_bins=n_bins)
    scaled_p = temp_res["scaled_probs"]
    scaled_correct = (scaled_p.argmax(axis=1) == y).astype(np.float64)
    scaled_ece, scaled_mce, scaled_aece, scaled_bins = _compute_reliability_bins(
        scaled_p.max(axis=1), scaled_correct, n_bins=n_bins
    )
    scaled_brier = _brier_from_probs(scaled_p, y)

    corr_mask = pred == y
    wrong_mask = ~corr_mask

    def _subset_stats(mask: np.ndarray) -> dict[str, Any]:
        c_sub = conf[mask]
        e_sub = ent[mask]
        ne_sub = norm_ent[mask]
        return {
            "count": int(mask.sum()),
            "mean_conf": round(float(c_sub.mean()), 6) if mask.any() else 0.0,
            "median_conf": round(float(np.median(c_sub)), 6) if mask.any() else 0.0,
            "mean_entropy": round(float(e_sub.mean()), 6) if mask.any() else 0.0,
            "median_entropy": round(float(np.median(e_sub)), 6) if mask.any() else 0.0,
            "conf_hist": make_histogram(c_sub, 0.0, 1.0, bins=20),
            "entropy_hist": make_histogram(ne_sub, 0.0, 1.0, bins=20),
        }

    order_conf = np.argsort(-conf, kind="mergesort")
    order_ent = np.argsort(ent, kind="mergesort")
    rc_conf, aurc_conf = _compute_risk_coverage(order_conf, y, pred, num_classes=p.shape[1])
    rc_ent, aurc_ent = _compute_risk_coverage(order_ent, y, pred, num_classes=p.shape[1])

    return {
        "n_samples": int(len(y)),
        "ece": round(ece, 6),
        "mce": round(mce, 6),
        "adaptive_ece": round(adaptive_ece, 6),
        "nll": round(nll, 6),
        "brier_score": round(brier, 6),
        "bins": raw_bins,
        "temp_source": temp_source,
        "optimal_temperature": temp_res["optimal_temperature"],
        "scaled_nll": temp_res["nll_after"],
        "scaled_ece": round(scaled_ece, 6),
        "scaled_mce": round(scaled_mce, 6),
        "scaled_adaptive_ece": round(scaled_aece, 6),
        "scaled_brier_score": round(scaled_brier, 6),
        "scaled_bins": scaled_bins,
        "correct_vs_wrong": {
            "correct": _subset_stats(corr_mask),
            "wrong": _subset_stats(wrong_mask),
        },
        "risk_coverage": {
            "by_confidence": rc_conf,
            "by_entropy": rc_ent,
            "aurc_confidence": round(aurc_conf, 6),
            "aurc_entropy": round(aurc_ent, 6),
        },
    }


def _build_sample_entry(
    idx: int,
    sample_id: str,
    y_true: np.ndarray,
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    p_row = arrays["probs"][idx]
    true_cls = int(y_true[idx])
    return {
        "index": int(idx),
        "id": sample_id,
        "true": true_cls,
        "pred": int(arrays["pred"][idx]),
        "conf": round(float(arrays["confidence"][idx]), 4),
        "p_true": round(float(p_row[true_cls]), 4),
        "entropy": round(float(arrays["entropy"][idx]), 4),
        "effective_classes": round(float(arrays["effective_classes"][idx]), 3),
        "margin": round(float(arrays["top2_margin"][idx]), 4),
        "probs": [round(float(v), 4) for v in p_row.tolist()],
    }


def compute_per_class_diagnostics(
    probs: np.ndarray,
    y_true: np.ndarray,
    sample_ids: list[str] | None = None,
    num_classes: int = NUM_CLASSES,
    top_k_errors: int = 40,
) -> dict[str, Any]:
    """Compute per-class precision/recall/F1/confidence/entropy, confusion matrices, and top error slices."""
    y = np.asarray(y_true, dtype=np.int64)
    arrays = compute_sample_arrays(probs)
    p = arrays["probs"]
    pred = arrays["pred"]
    conf = arrays["confidence"]
    ent = arrays["entropy"]
    ids = sample_ids if sample_ids is not None else [f"sample_{i:05d}" for i in range(len(y))]

    base = compute_classification_metrics(y, pred, num_classes=num_classes)
    cm = np.asarray(base["confusion_matrix"], dtype=np.int64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = np.round(cm.astype(np.float64) / row_sums, 6)

    total_n = max(1, len(y))
    per_class_table: list[dict[str, Any]] = []
    for c in range(num_classes):
        support = int(cm[c, :].sum())
        pred_cnt = int(cm[:, c].sum())
        tp = int(cm[c, c])
        precision = tp / pred_cnt if pred_cnt > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = float(base["per_class_f1"].get(str(c), 0.0))

        cls_mask = y == c
        corr_mask = cls_mask & (pred == c)
        wrong_mask = cls_mask & (pred != c)

        off_diag = [(j, int(cm[c, j])) for j in range(num_classes) if j != c and cm[c, j] > 0]
        off_diag.sort(key=lambda pair: -pair[1])
        top_conf = [
            {
                "class_id": int(j),
                "short_name": CLASS_SHORT_NAMES[j] if j < len(CLASS_SHORT_NAMES) else f"C{j}",
                "count": cnt,
                "share": round(cnt / max(1, support), 4),
            }
            for j, cnt in off_diag[:2]
        ]

        per_class_table.append(
            {
                "class_id": c,
                "name": CLASS_NAMES[c] if c < len(CLASS_NAMES) else f"Class {c}",
                "short_name": CLASS_SHORT_NAMES[c] if c < len(CLASS_SHORT_NAMES) else f"C{c}",
                "support": support,
                "pred_count": pred_cnt,
                "support_share": round(support / total_n, 6),
                "pred_share": round(pred_cnt / total_n, 6),
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
                "mean_p_true": round(float(p[cls_mask, c].mean()), 6) if cls_mask.any() else None,
                "mean_conf_correct": round(float(conf[corr_mask].mean()), 6) if corr_mask.any() else None,
                "mean_conf_wrong": round(float(conf[wrong_mask].mean()), 6) if wrong_mask.any() else None,
                "mean_entropy": round(float(ent[cls_mask].mean()), 6) if cls_mask.any() else None,
                "top_confusions": top_conf,
            }
        )

    wrong_indices = np.where(pred != y)[0]
    if len(wrong_indices) > 0:
        overconf_order = wrong_indices[np.argsort(-conf[wrong_indices], kind="mergesort")][:top_k_errors]
        p_true_wrong = p[wrong_indices, y[wrong_indices]]
        nearmiss_order = wrong_indices[np.argsort(-p_true_wrong, kind="mergesort")][:top_k_errors]
    else:
        overconf_order = np.array([], dtype=np.int64)
        nearmiss_order = np.array([], dtype=np.int64)

    high_ent_order = np.argsort(-ent, kind="mergesort")[:top_k_errors]

    return {
        "weighted_f1": base["weighted_f1"],
        "macro_f1": base["macro_f1"],
        "accuracy": base["accuracy"],
        "per_class_f1": base["per_class_f1"],
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_norm": cm_norm.tolist(),
        "per_class_table": per_class_table,
        "worst_overconfident_errors": [_build_sample_entry(int(i), ids[int(i)], y, arrays) for i in overconf_order],
        "highest_entropy_samples": [_build_sample_entry(int(i), ids[int(i)], y, arrays) for i in high_ent_order],
        "near_miss_errors": [_build_sample_entry(int(i), ids[int(i)], y, arrays) for i in nearmiss_order],
    }


def filter_confusion_cell_samples(
    probs: np.ndarray,
    y_true: np.ndarray,
    sample_ids: list[str],
    true_cls: int,
    pred_cls: int,
    limit: int = 48,
) -> list[dict[str, Any]]:
    """Return samples in confusion cell ``(true_cls, pred_cls)`` sorted by predicted confidence."""
    y = np.asarray(y_true, dtype=np.int64)
    arrays = compute_sample_arrays(probs)
    mask = (y == int(true_cls)) & (arrays["pred"] == int(pred_cls))
    indices = np.where(mask)[0]
    if len(indices) == 0:
        return []
    order = indices[np.argsort(-arrays["confidence"][indices], kind="mergesort")][:limit]
    return [_build_sample_entry(int(i), sample_ids[int(i)], y, arrays) for i in order]


def compute_photometric_slices(
    probs: np.ndarray,
    y_true: np.ndarray,
    sky_med: np.ndarray,
    std_gray: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> dict[str, list[dict[str, Any]]]:
    """Slice performance across sky brightness regimes and frame contrast (``std_gray``) quartiles."""
    y = np.asarray(y_true, dtype=np.int64)
    sky = np.asarray(sky_med, dtype=np.float64)
    std_g = np.asarray(std_gray, dtype=np.float64)
    arrays = compute_sample_arrays(probs)
    pred = arrays["pred"]
    conf = arrays["confidence"]
    ent = arrays["entropy"]

    def _slice_row(label: str, mask: np.ndarray) -> dict[str, Any]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {
                "label": label,
                "count": 0,
                "accuracy": None,
                "weighted_f1": None,
                "mean_conf": None,
                "mean_entropy": None,
            }
        return {
            "label": label,
            "count": cnt,
            "accuracy": round(float(np.mean(pred[mask] == y[mask])), 6),
            "weighted_f1": round(_fast_wf1(y[mask], pred[mask], num_classes=num_classes), 6),
            "mean_conf": round(float(conf[mask].mean()), 6),
            "mean_entropy": round(float(ent[mask].mean()), 6),
        }

    sky_masks = [
        ("Dark (< 32)", sky < 32.0),
        ("Nominal (32 - 35)", (sky >= 32.0) & (sky < 35.0)),
        ("Elevated (35 - 42)", (sky >= 35.0) & (sky < 42.0)),
        ("Bright (>= 42)", sky >= 42.0),
    ]
    sky_slices = [_slice_row(lbl, m) for lbl, m in sky_masks]

    std_slices: list[dict[str, Any]] = []
    finite_std = std_g[np.isfinite(std_g)]
    if len(finite_std) >= 4:
        qs = np.quantile(finite_std, [0.0, 0.25, 0.5, 0.75, 1.0])
        for qi in range(4):
            lo, hi = float(qs[qi]), float(qs[qi + 1])
            if qi == 0:
                m = (std_g >= lo) & (std_g <= hi)
            else:
                m = (std_g > lo) & (std_g <= hi)
            std_slices.append(_slice_row(f"Q{qi + 1} ({lo:.1f} - {hi:.1f})", m))

    return {"sky_slices": sky_slices, "std_gray_slices": std_slices}


def compute_external_diagnostics(
    probs: np.ndarray,
    y_true: np.ndarray,
    logits: np.ndarray | None = None,
    sample_ids: list[str] | None = None,
    sky_med: np.ndarray | None = None,
    std_gray: np.ndarray | None = None,
    num_classes: int = NUM_CLASSES,
    top_k_errors: int = 40,
) -> dict[str, Any]:
    """Assemble full supervised external diagnostics for one run/split."""
    dist = compute_distribution_stats(probs, logits=logits, num_classes=num_classes)
    cal = compute_calibration_metrics(probs, y_true, logits=logits)
    per_cls = compute_per_class_diagnostics(
        probs, y_true, sample_ids=sample_ids, num_classes=num_classes, top_k_errors=top_k_errors
    )
    slices = (
        compute_photometric_slices(probs, y_true, sky_med, std_gray, num_classes=num_classes)
        if sky_med is not None and std_gray is not None
        else {"sky_slices": [], "std_gray_slices": []}
    )
    return {
        "n_samples": int(len(y_true)),
        "has_logits": logits is not None,
        "distribution": dist,
        "calibration": cal,
        "per_class": per_cls,
        "photometric_slices": slices,
    }


def _distribution_divergences(p_test: np.ndarray, p_ref: np.ndarray) -> dict[str, float]:
    eps = 1e-8
    pt = np.asarray(p_test, dtype=np.float64)
    pr = np.asarray(p_ref, dtype=np.float64)
    tv = 0.5 * float(np.sum(np.abs(pt - pr)))
    pt_s = (pt + eps) / np.sum(pt + eps)
    pr_s = (pr + eps) / np.sum(pr + eps)
    m = 0.5 * (pt_s + pr_s)
    kl_t_r = float(np.sum(pt_s * np.log(pt_s / pr_s)))
    js = 0.5 * float(np.sum(pt_s * np.log(pt_s / m))) + 0.5 * float(np.sum(pr_s * np.log(pr_s / m)))
    return {
        "tv_distance": round(tv, 6),
        "js_divergence": round(max(0.0, js), 6),
        "kl_test_to_ref": round(max(0.0, kl_t_r), 6),
    }


def compute_shift_diagnostics(
    clean_probs: np.ndarray,
    test_probs: np.ndarray,
    clean_y: np.ndarray | None = None,
    ov_probs: np.ndarray | None = None,
    ov_y: np.ndarray | None = None,
    test_probs_b: np.ndarray | None = None,
    test_ids: list[str] | None = None,
    num_classes: int = NUM_CLASSES,
    top_k_disagreements: int = 48,
) -> dict[str, Any]:
    """Compare Clean OOF vs Public Test (and Overexposed OOF) distributions + optional dual-model drift."""
    clean_dist = compute_distribution_stats(clean_probs, num_classes=num_classes)
    test_dist = compute_distribution_stats(test_probs, num_classes=num_classes)

    clean_oof_shares = np.asarray(clean_dist["pred_shares"], dtype=np.float64)
    test_pred_shares = np.asarray(test_dist["pred_shares"], dtype=np.float64)
    test_soft_shares = np.asarray(test_dist["mean_probs"], dtype=np.float64)

    if clean_y is not None and len(clean_y) > 0:
        gt_counts = np.bincount(np.asarray(clean_y, dtype=np.int64), minlength=num_classes)
        clean_gt_shares = gt_counts / float(len(clean_y))
    else:
        clean_gt_shares = clean_oof_shares

    div_vs_oof = _distribution_divergences(test_pred_shares, clean_oof_shares)
    div_vs_gt = _distribution_divergences(test_pred_shares, clean_gt_shares)

    class_shift_rows = []
    for c in range(num_classes):
        class_shift_rows.append(
            {
                "class_id": c,
                "name": CLASS_NAMES[c] if c < len(CLASS_NAMES) else f"Class {c}",
                "short_name": CLASS_SHORT_NAMES[c] if c < len(CLASS_SHORT_NAMES) else f"C{c}",
                "clean_gt_share": round(float(clean_gt_shares[c]), 6),
                "clean_oof_share": round(float(clean_oof_shares[c]), 6),
                "test_pred_share": round(float(test_pred_shares[c]), 6),
                "test_soft_share": round(float(test_soft_shares[c]), 6),
                "test_pred_count": int(test_dist["pred_counts"][c]),
                "delta_vs_gt": round(float(test_pred_shares[c] - clean_gt_shares[c]), 6),
                "delta_vs_oof": round(float(test_pred_shares[c] - clean_oof_shares[c]), 6),
                "test_mean_conf": test_dist["per_pred_class_conf"][c],
                "test_mean_entropy": test_dist["per_pred_class_entropy"][c],
            }
        )

    ov_dist = compute_distribution_stats(ov_probs, num_classes=num_classes) if ov_probs is not None else None
    ov_wf1 = None
    if ov_probs is not None and ov_y is not None and len(ov_y) > 0:
        ov_wf1 = round(_fast_wf1(np.asarray(ov_y, dtype=np.int64), normalize_probs(ov_probs).argmax(axis=1)), 6)

    comparison = None
    if test_probs_b is not None:
        pa = normalize_probs(test_probs)
        pb = normalize_probs(test_probs_b)
        if pa.shape != pb.shape:
            raise ValueError(f"Test probs shape mismatch: {pa.shape} vs {pb.shape}")
        arr_a = compute_sample_arrays(pa)
        arr_b = compute_sample_arrays(pb)
        pred_a = arr_a["pred"]
        pred_b = arr_b["pred"]
        agree = pred_a == pred_b
        l1_diff = np.sum(np.abs(pa - pb), axis=1)
        flip_cm = np.bincount(pred_a * num_classes + pred_b, minlength=num_classes * num_classes).reshape(
            num_classes, num_classes
        )

        disagree_idx = np.where(~agree)[0]
        ids = test_ids if test_ids is not None else [f"test_{i:05d}" for i in range(len(pa))]
        top_disagree: list[dict[str, Any]] = []
        if len(disagree_idx) > 0:
            order = disagree_idx[np.argsort(-l1_diff[disagree_idx], kind="mergesort")][:top_k_disagreements]
            for idx in order:
                i = int(idx)
                top_disagree.append(
                    {
                        "index": i,
                        "id": ids[i],
                        "pred_a": int(pred_a[i]),
                        "conf_a": round(float(arr_a["confidence"][i]), 4),
                        "entropy_a": round(float(arr_a["entropy"][i]), 4),
                        "probs_a": [round(float(v), 4) for v in pa[i].tolist()],
                        "pred_b": int(pred_b[i]),
                        "conf_b": round(float(arr_b["confidence"][i]), 4),
                        "entropy_b": round(float(arr_b["entropy"][i]), 4),
                        "probs_b": [round(float(v), 4) for v in pb[i].tolist()],
                        "l1_diff": round(float(l1_diff[i]), 4),
                    }
                )

        comparison = {
            "n_samples": int(len(pa)),
            "agreement_rate": round(float(np.mean(agree)), 6),
            "disagreement_count": int((~agree).sum()),
            "mean_l1_prob_diff": round(float(l1_diff.mean()), 6),
            "flip_matrix": flip_cm.tolist(),
            "model_b_distribution": compute_distribution_stats(pb, num_classes=num_classes),
            "top_disagreements": top_disagree,
        }

    return {
        "clean_distribution": clean_dist,
        "test_distribution": test_dist,
        "overexposed_distribution": ov_dist,
        "overexposed_wf1": ov_wf1,
        "divergences_vs_oof": div_vs_oof,
        "divergences_vs_gt": div_vs_gt,
        "class_shift_table": class_shift_rows,
        "comparison": comparison,
    }


def _safe_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def parse_history_csv(history_csv: Path) -> dict[str, Any]:
    """Normalize both legacy (``model/train.py``) and overnight ``history.csv`` schemas."""
    df = pd.read_csv(history_csv)
    if df.empty:
        return {"epochs": [], "summary": {"epochs_ran": 0}}

    epochs: list[dict[str, Any]] = []
    stage_transitions: list[int] = []
    prev_stage: int | None = None

    for _, row in df.iterrows():
        ep = int(row["epoch"])
        stage = int(row["stage"]) if "stage" in df.columns and not pd.isna(row["stage"]) else 1
        if prev_stage is not None and stage != prev_stage:
            stage_transitions.append(ep)
        prev_stage = stage

        tr_loss = _safe_float(row.get("train_loss"))
        val_loss = _safe_float(row.get("clean_val_loss", row.get("val_loss")))
        val_wf1 = _safe_float(row.get("clean_val_wf1", row.get("val_weighted_f1")))
        val_mf1 = _safe_float(row.get("clean_val_mf1", row.get("val_macro_f1")))
        val_acc = _safe_float(row.get("clean_val_acc", row.get("val_acc")))

        ov_loss = _safe_float(row.get("ov_val_loss"))
        ov_wf1 = _safe_float(row.get("ov_val_wf1"))
        ov_acc = _safe_float(row.get("ov_val_acc"))

        lr_min = _safe_float(row.get("min_lr", row.get("lr_backbone")))
        lr_max = _safe_float(row.get("max_lr", row.get("lr_backbone")))
        ep_sec = _safe_float(row.get("epoch_sec"))
        improved = bool(row["improved"]) if "improved" in df.columns and not pd.isna(row["improved"]) else False
        gen_gap = (val_loss - tr_loss) if (val_loss is not None and tr_loss is not None) else None

        epochs.append(
            {
                "epoch": ep,
                "stage": stage,
                "train_loss": None if tr_loss is None else round(tr_loss, 6),
                "val_loss": None if val_loss is None else round(val_loss, 6),
                "val_wf1": None if val_wf1 is None else round(val_wf1, 6),
                "val_mf1": None if val_mf1 is None else round(val_mf1, 6),
                "val_acc": None if val_acc is None else round(val_acc, 6),
                "ov_val_loss": None if ov_loss is None else round(ov_loss, 6),
                "ov_val_wf1": None if ov_wf1 is None else round(ov_wf1, 6),
                "ov_val_acc": None if ov_acc is None else round(ov_acc, 6),
                "lr_min": lr_min,
                "lr_max": lr_max,
                "epoch_sec": ep_sec,
                "improved": improved,
                "gen_gap": None if gen_gap is None else round(gen_gap, 6),
            }
        )

    wf1_pairs = [(r["epoch"], r["val_wf1"]) for r in epochs if r["val_wf1"] is not None]
    loss_pairs = [(r["epoch"], r["val_loss"]) for r in epochs if r["val_loss"] is not None]
    best_wf1_ep, best_wf1 = max(wf1_pairs, key=lambda x: x[1]) if wf1_pairs else (0, 0.0)
    improved_eps = [r["epoch"] for r in epochs if r.get("improved")]
    best_ckpt_ep = improved_eps[-1] if improved_eps else best_wf1_ep
    min_loss_ep, min_loss = min(loss_pairs, key=lambda x: x[1]) if loss_pairs else (0, 0.0)

    conv_95_ep = None
    if wf1_pairs:
        thresh = 0.95 * best_wf1
        for ep, wf1 in wf1_pairs:
            if wf1 >= thresh:
                conv_95_ep = ep
                break

    secs = [r["epoch_sec"] for r in epochs if r["epoch_sec"] is not None]
    total_sec = sum(secs) if secs else 0.0

    summary = {
        "epochs_ran": len(epochs),
        "best_wf1_epoch": best_wf1_ep,
        "best_ckpt_epoch": best_ckpt_ep,
        "best_wf1": round(best_wf1, 6),
        "min_val_loss_epoch": min_loss_ep,
        "min_val_loss": round(min_loss, 6),
        "loss_vs_wf1_divergence_epochs": int(best_wf1_ep - min_loss_ep) if wf1_pairs and loss_pairs else 0,
        "final_gen_gap": epochs[-1]["gen_gap"],
        "convergence_epoch_95pct": conv_95_ep,
        "total_sec": round(total_sec, 2),
        "mean_epoch_sec": round(total_sec / len(secs), 2) if secs else None,
        "stage_transitions": stage_transitions,
    }
    return {"epochs": epochs, "summary": summary}
