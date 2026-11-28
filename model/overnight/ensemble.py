"""Cross-architecture OOF blending, nested-CV class multipliers, and verified submission export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from data.cleaning import DEFAULT_CLEAN_FOLDS
from eval.metrics import compute_classification_metrics
from model.overnight import NUM_CLASSES, OUT_ROOT, SUB_ROOT, write_json_atomic, write_text_atomic
from model.overnight.splits import DEFAULT_OVEREXPOSED_FOLDS, ensure_splits
from model.overnight.tta import save_npy_atomic
from model.predict import DEFAULT_TEST_CSV, write_and_verify_submission


def fast_weighted_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES) -> float:
    """Exact, fast Weighted F1 matching ``sklearn.metrics.f1_score(..., average='weighted')``."""
    cm = np.bincount(y_true * num_classes + y_pred, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_count = cm.sum(axis=0).astype(np.float64)
    denom = tp + 0.5 * (pred_count - tp + support - tp)
    f1 = np.where(denom > 0.0, tp / np.maximum(denom, 1e-12), 0.0)
    total = support.sum()
    return float((f1 * support).sum() / total) if total > 0.0 else 0.0


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _blend_predictions(
    arrays: list[np.ndarray],
    weights: np.ndarray,
    mode: str,
) -> np.ndarray:
    blended = np.zeros_like(arrays[0], dtype=np.float64)
    for w, arr in zip(weights, arrays, strict=True):
        blended += float(w) * arr.astype(np.float64)
    if mode == "logit":
        return _softmax(blended)
    row_sums = blended.sum(axis=1, keepdims=True)
    return blended / np.maximum(row_sums, 1e-12)


def _optimize_simplex_weights(
    arrays: list[np.ndarray],
    y_true: np.ndarray,
    mode: str,
    n_dirichlet: int = 4000,
    seed: int = 42,
) -> np.ndarray:
    """Find non-negative simplex weights maximizing Weighted F1 via Dirichlet + Powell."""
    m = len(arrays)
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    rng = np.random.default_rng(seed)
    candidates: list[np.ndarray] = [np.full(m, 1.0 / m, dtype=np.float64)]
    for i in range(m):
        e = np.zeros(m, dtype=np.float64)
        e[i] = 1.0
        candidates.append(e)
    candidates.extend(rng.dirichlet(np.ones(m), size=n_dirichlet))

    best_w = candidates[0]
    best_score = -1.0
    for w in candidates:
        probs = _blend_predictions(arrays, w, mode=mode)
        score = fast_weighted_f1(y_true, probs.argmax(axis=1))
        if score > best_score:
            best_score = score
            best_w = w

    def _obj(raw: np.ndarray) -> float:
        ex = np.exp(raw - raw.max())
        w = ex / ex.sum()
        probs = _blend_predictions(arrays, w, mode=mode)
        return -fast_weighted_f1(y_true, probs.argmax(axis=1))

    z0 = np.log(np.maximum(best_w, 1e-4))
    z0 -= z0.mean()
    res = minimize(_obj, z0, method="Powell", options={"maxiter": 600, "xtol": 1e-3, "ftol": 1e-4})
    ex = np.exp(res.x - res.x.max())
    w_powell = ex / ex.sum()
    p_powell = _blend_predictions(arrays, w_powell, mode=mode)
    if fast_weighted_f1(y_true, p_powell.argmax(axis=1)) >= best_score:
        return w_powell
    return best_w


def optimize_ensemble_with_nested_cv(
    model_names: list[str],
    oof_probs_list: list[np.ndarray],
    oof_logits_list: list[np.ndarray],
    y_clean: np.ndarray,
    folds: np.ndarray,
    seed: int = 42,
) -> dict:
    """Compare equal vs Dirichlet+Powell prob/logit blends via 5-fold nested CV."""
    m = len(model_names)
    equal_w = np.full(m, 1.0 / m, dtype=np.float64)

    strategies: list[dict] = []
    for mode, arrs in (("prob", oof_probs_list), ("logit", oof_logits_list)):
        eq_probs = _blend_predictions(arrs, equal_w, mode=mode)
        eq_wf1 = fast_weighted_f1(y_clean, eq_probs.argmax(axis=1))
        strategies.append(
            {
                "name": f"equal_{mode}",
                "mode": mode,
                "nested_cv_wf1": eq_wf1,
                "full_oof_wf1": eq_wf1,
                "weights": equal_w,
            }
        )

        nested_preds = np.empty(len(y_clean), dtype=np.int64)
        fold_weights: list[np.ndarray] = []
        for k in range(5):
            tr = folds != k
            va = folds == k
            tr_arrs = [a[tr] for a in arrs]
            va_arrs = [a[va] for a in arrs]
            wk = _optimize_simplex_weights(tr_arrs, y_clean[tr], mode=mode, seed=seed + k)
            fold_weights.append(wk)
            va_probs = _blend_predictions(va_arrs, wk, mode=mode)
            nested_preds[va] = va_probs.argmax(axis=1)

        nested_wf1 = fast_weighted_f1(y_clean, nested_preds)
        bag_w = np.mean(fold_weights, axis=0)
        bag_w /= bag_w.sum()
        bag_probs = _blend_predictions(arrs, bag_w, mode=mode)
        bag_oof_wf1 = fast_weighted_f1(y_clean, bag_probs.argmax(axis=1))
        strategies.append(
            {
                "name": f"opt_{mode}",
                "mode": mode,
                "nested_cv_wf1": nested_wf1,
                "full_oof_wf1": bag_oof_wf1,
                "weights": bag_w,
            }
        )

    best = max(strategies, key=lambda s: (round(s["nested_cv_wf1"], 6), round(s["full_oof_wf1"], 6)))
    return {
        "chosen": best["name"],
        "mode": best["mode"],
        "weights": {name: round(float(w), 6) for name, w in zip(model_names, best["weights"], strict=True)},
        "weights_array": best["weights"],
        "nested_cv_wf1": round(float(best["nested_cv_wf1"]), 6),
        "full_oof_wf1": round(float(best["full_oof_wf1"]), 6),
        "candidates": [
            {
                "name": s["name"],
                "mode": s["mode"],
                "nested_cv_wf1": round(float(s["nested_cv_wf1"]), 6),
                "full_oof_wf1": round(float(s["full_oof_wf1"]), 6),
                "weights": {name: round(float(w), 4) for name, w in zip(model_names, s["weights"], strict=True)},
            }
            for s in strategies
        ],
    }


def _fit_multipliers_single_split(
    probs: np.ndarray,
    y_true: np.ndarray,
    method: str,
    reg: float,
    num_classes: int = NUM_CLASSES,
) -> np.ndarray:
    """Fit bounded log-multipliers ``u in [log(0.5), log(2.0)]`` using Powell or Nelder-Mead."""
    low = float(np.log(0.5))
    high = float(np.log(2.0))

    def _obj(u: np.ndarray) -> float:
        u_clip = np.clip(u, low, high)
        preds = (probs * np.exp(u_clip)).argmax(axis=1)
        wf1 = fast_weighted_f1(y_true, preds, num_classes=num_classes)
        return -wf1 + float(reg) * float(np.mean(u_clip**2))

    # Build multi-start initializations: zero, inverse-frequency damped, and class-recall heuristic
    u_zero = np.zeros(num_classes, dtype=np.float64)
    counts = np.bincount(y_true, minlength=num_classes).astype(np.float64)
    mean_c = counts.mean()
    u_inv = np.clip(0.15 * np.log(np.maximum(mean_c, 1.0) / np.maximum(counts, 1.0)), low, high)

    base_preds = probs.argmax(axis=1)
    cm = np.bincount(y_true * num_classes + base_preds, minlength=num_classes**2).reshape(num_classes, num_classes)
    recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    prec = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
    u_bal = np.clip(0.25 * np.log(np.maximum(prec, 0.2) / np.maximum(recall, 0.2)), low, high)

    best_u = u_zero.copy()
    best_val = _obj(best_u)

    for u0 in (u_zero, u_inv, u_bal):
        if method == "powell":
            res = minimize(
                _obj,
                u0,
                method="Powell",
                bounds=[(low, high)] * num_classes,
                options={"maxiter": 600, "xtol": 1e-3, "ftol": 1e-4},
            )
        elif method == "nelder-mead":
            simplex = np.tile(u0, (num_classes + 1, 1))
            for i in range(num_classes):
                step = 0.15 if simplex[i + 1, i] + 0.15 <= high else -0.15
                simplex[i + 1, i] += step
            res = minimize(
                _obj,
                u0,
                method="Nelder-Mead",
                options={"initial_simplex": simplex, "maxiter": 1200, "xatol": 1e-3, "fatol": 1e-4},
            )
        else:
            raise ValueError(f"Unknown multiplier optimization method '{method}'.")

        u_cand = np.clip(res.x, low, high)
        val = _obj(u_cand)
        if val < best_val:
            best_val = val
            best_u = u_cand

    return best_u


def fit_class_multipliers_nested_cv(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    min_gain: float = 0.0005,
) -> dict:
    """Fit per-class multipliers via Powell & Nelder-Mead with strict 5-fold nested CV."""
    raw_wf1 = fast_weighted_f1(y_true, oof_probs.argmax(axis=1))
    trials: list[dict] = []

    for method in ("powell", "nelder-mead"):
        for reg in (0.0, 0.002, 0.005):
            nested_preds = np.empty(len(y_true), dtype=np.int64)
            fold_us: list[np.ndarray] = []
            for k in range(5):
                tr = folds != k
                va = folds == k
                uk = _fit_multipliers_single_split(oof_probs[tr], y_true[tr], method=method, reg=reg)
                fold_us.append(uk)
                mk = np.exp(uk)
                nested_preds[va] = (oof_probs[va] * mk).argmax(axis=1)

            nested_wf1 = fast_weighted_f1(y_true, nested_preds)
            bag_u = np.mean(fold_us, axis=0)
            bag_m = np.exp(bag_u)
            bag_oof_wf1 = fast_weighted_f1(y_true, (oof_probs * bag_m).argmax(axis=1))
            trials.append(
                {
                    "method": method,
                    "reg": float(reg),
                    "nested_cv_wf1": round(float(nested_wf1), 6),
                    "bagged_oof_wf1": round(float(bag_oof_wf1), 6),
                    "delta_nested_vs_raw": round(float(nested_wf1 - raw_wf1), 6),
                    "multipliers": [round(float(v), 5) for v in bag_m],
                }
            )

    best_powell = max((t for t in trials if t["method"] == "powell"), key=lambda t: t["nested_cv_wf1"])
    best_nm = max((t for t in trials if t["method"] == "nelder-mead"), key=lambda t: t["nested_cv_wf1"])
    best_overall = max(trials, key=lambda t: t["nested_cv_wf1"])

    use_multipliers = (best_overall["nested_cv_wf1"] - raw_wf1) > float(min_gain)
    applied_m = (
        np.asarray(best_overall["multipliers"], dtype=np.float64)
        if use_multipliers
        else np.ones(NUM_CLASSES, dtype=np.float64)
    )
    return {
        "raw_oof_wf1": round(float(raw_wf1), 6),
        "best_powell": best_powell,
        "best_nelder_mead": best_nm,
        "best_overall": best_overall,
        "use_multipliers": bool(use_multipliers),
        "applied_multipliers": [round(float(v), 5) for v in applied_m],
        "all_trials": trials,
    }


def _load_experiment_artifacts(exp_dir: Path) -> dict:
    metrics = json.loads((exp_dir / "oof_metrics.json").read_text(encoding="utf-8"))
    return {
        "name": exp_dir.name,
        "dir": exp_dir,
        "metrics": metrics,
        "oof_clean_probs": np.load(exp_dir / "oof_clean_probs.npy"),
        "oof_clean_logits": np.load(exp_dir / "oof_clean_logits.npy"),
        "oof_ov_probs": np.load(exp_dir / "oof_overexposed_probs.npy"),
        "test_probs": np.load(exp_dir / "test_probs.npy"),
        "test_logits": np.load(exp_dir / "test_logits.npy"),
    }


def select_clean_ensemble_models(
    out_root: Path,
    explicit_models: list[str] | None = None,
) -> list[str]:
    """Select completed clean 5-fold models (best loss variant per backbone + any stretch)."""
    if explicit_models is not None:
        return explicit_models

    completed: list[dict] = []
    for oof_json in sorted(out_root.glob("*/oof_metrics.json")):
        exp_dir = oof_json.parent
        required = (
            exp_dir / "oof_clean_probs.npy",
            exp_dir / "oof_clean_logits.npy",
            exp_dir / "oof_overexposed_probs.npy",
            exp_dir / "test_probs.npy",
            exp_dir / "test_logits.npy",
        )
        if not all(p.exists() for p in required):
            continue
        m = json.loads(oof_json.read_text(encoding="utf-8"))
        if m.get("include_overexposed", False):
            continue
        completed.append(m)

    if not completed:
        raise FileNotFoundError(f"No completed clean 5-fold models with test predictions in {out_root}")

    # Pick best loss (ce vs focal) per backbone, plus any distinct kd/pseudo experiments
    best_base_by_backbone: dict[str, dict] = {}
    extras: list[str] = []
    for m in completed:
        name = str(m["experiment_name"])
        loss = str(m.get("loss_type", ""))
        bkey = str(m.get("backbone_key", name))
        if loss in ("ce", "focal") and ("__kd_" not in name and "__pseudo" not in name):
            prev = best_base_by_backbone.get(bkey)
            if prev is None or float(m["clean_oof_weighted_f1"]) > float(prev["clean_oof_weighted_f1"]):
                best_base_by_backbone[bkey] = m
        else:
            extras.append(name)

    selected = [m["experiment_name"] for m in sorted(best_base_by_backbone.values(), key=lambda x: -float(x["clean_oof_weighted_f1"]))]
    selected.extend(sorted(extras))
    return selected


def run_ensembling_and_submissions(
    out_root: Path = OUT_ROOT,
    sub_root: Path = SUB_ROOT,
    clean_folds_csv: Path = DEFAULT_CLEAN_FOLDS,
    ov_folds_csv: Path = DEFAULT_OVEREXPOSED_FOLDS,
    test_csv: Path = DEFAULT_TEST_CSV,
    clean_model_names: list[str] | None = None,
    hedged_model_name: str | None = None,
    sub1_name: str = "sub_281126_clean_ensemble.csv",
    sub2_name: str = "sub_281126_hedged_ensemble.csv",
) -> dict:
    """Optimize cross-architecture blend + nested-CV multipliers and export Submission 1 & 2."""
    clean_df, ov_df = ensure_splits(clean_folds_path=clean_folds_csv, overexposed_folds_path=ov_folds_csv)
    y_clean = clean_df["label"].to_numpy(dtype=np.int64)
    folds = clean_df["fold"].to_numpy(dtype=np.int64)
    y_ov = ov_df["true_label"].to_numpy(dtype=np.int64)
    sample_df = pd.read_csv(test_csv)

    selected_clean = select_clean_ensemble_models(out_root, explicit_models=clean_model_names)
    loaded_clean = [_load_experiment_artifacts(out_root / name) for name in selected_clean]

    blend_info = optimize_ensemble_with_nested_cv(
        model_names=[x["name"] for x in loaded_clean],
        oof_probs_list=[x["oof_clean_probs"] for x in loaded_clean],
        oof_logits_list=[x["oof_clean_logits"] for x in loaded_clean],
        y_clean=y_clean,
        folds=folds,
    )
    w_arr = blend_info["weights_array"]
    mode = blend_info["mode"]

    clean_ens_oof_probs = _blend_predictions([x["oof_clean_probs"] if mode == "prob" else x["oof_clean_logits"] for x in loaded_clean], w_arr, mode=mode)
    clean_ens_ov_probs = _blend_predictions([x["oof_ov_probs"] for x in loaded_clean], w_arr, mode="prob")
    clean_ens_test_probs = _blend_predictions([x["test_probs"] if mode == "prob" else x["test_logits"] for x in loaded_clean], w_arr, mode=mode)

    clean_ens_metrics = compute_classification_metrics(y_clean, clean_ens_oof_probs.argmax(axis=1), num_classes=NUM_CLASSES)
    clean_ens_ov_metrics = compute_classification_metrics(y_ov, clean_ens_ov_probs.argmax(axis=1), num_classes=NUM_CLASSES)

    mult_clean = fit_class_multipliers_nested_cv(clean_ens_oof_probs, y_clean, folds)
    m_clean_arr = np.asarray(mult_clean["applied_multipliers"], dtype=np.float64)
    sub1_probs = clean_ens_test_probs * m_clean_arr
    sub1_probs = (sub1_probs / np.maximum(sub1_probs.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)

    sub1_path = sub_root / sub1_name
    save_npy_atomic(sub1_probs, sub_root / f"probs_{sub1_path.stem}.npy")
    write_and_verify_submission(sample_df, sub1_probs, sub1_path, clean_folds_csv=clean_folds_csv)

    # Locate hedged model for Submission 2
    if hedged_model_name is None:
        hedged_candidates = []
        for oof_json in sorted(out_root.glob("*/oof_metrics.json")):
            m = json.loads(oof_json.read_text(encoding="utf-8"))
            if m.get("include_overexposed", False) and (oof_json.parent / "test_probs.npy").exists():
                hedged_candidates.append(m)
        if hedged_candidates:
            hedged_candidates.sort(key=lambda x: (0.7 * float(x["clean_oof_weighted_f1"]) + 0.3 * float(x["overexposed_oof_weighted_f1"])), reverse=True)
            hedged_model_name = hedged_candidates[0]["experiment_name"]

    hedged_report = None
    sub2_path = sub_root / sub2_name
    if hedged_model_name is not None:
        h_art = _load_experiment_artifacts(out_root / hedged_model_name)
        alpha_grid = [round(float(a), 2) for a in np.arange(0.15, 0.501, 0.05)]
        base_clean_wf1 = float(clean_ens_metrics["weighted_f1"])
        sweep: list[dict] = []

        for alpha in alpha_grid:
            p_clean_blend = (1.0 - alpha) * clean_ens_oof_probs + alpha * h_art["oof_clean_probs"]
            p_ov_blend = (1.0 - alpha) * clean_ens_ov_probs + alpha * h_art["oof_ov_probs"]
            c_wf1 = fast_weighted_f1(y_clean, p_clean_blend.argmax(axis=1))
            o_wf1 = fast_weighted_f1(y_ov, p_ov_blend.argmax(axis=1))
            sweep.append(
                {
                    "alpha": alpha,
                    "clean_oof_wf1": round(c_wf1, 6),
                    "overexposed_oof_wf1": round(o_wf1, 6),
                    "combined_score": round(0.70 * c_wf1 + 0.30 * o_wf1, 6),
                    "clean_drop": round(base_clean_wf1 - c_wf1, 6),
                    "feasible": bool((base_clean_wf1 - c_wf1) <= 0.005),
                }
            )

        feasible = [s for s in sweep if s["feasible"]]
        best_h = max(feasible if feasible else sweep, key=lambda s: s["combined_score"])
        best_alpha = float(best_h["alpha"])

        h_oof_clean = (1.0 - best_alpha) * clean_ens_oof_probs + best_alpha * h_art["oof_clean_probs"]
        h_oof_ov = (1.0 - best_alpha) * clean_ens_ov_probs + best_alpha * h_art["oof_ov_probs"]
        h_test = (1.0 - best_alpha) * clean_ens_test_probs + best_alpha * h_art["test_probs"]

        mult_hedged = fit_class_multipliers_nested_cv(h_oof_clean, y_clean, folds)
        m_hedged_arr = np.asarray(mult_hedged["applied_multipliers"], dtype=np.float64)
        sub2_probs = h_test * m_hedged_arr
        sub2_probs = (sub2_probs / np.maximum(sub2_probs.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)

        save_npy_atomic(sub2_probs, sub_root / f"probs_{sub2_path.stem}.npy")
        write_and_verify_submission(sample_df, sub2_probs, sub2_path, clean_folds_csv=clean_folds_csv)

        hedged_report = {
            "hedged_model": hedged_model_name,
            "chosen_alpha": best_alpha,
            "clean_oof_wf1": best_h["clean_oof_wf1"],
            "overexposed_oof_wf1": best_h["overexposed_oof_wf1"],
            "combined_score": best_h["combined_score"],
            "multipliers": mult_hedged,
            "alpha_sweep": sweep,
            "submission_csv": str(sub2_path),
            "agreement_with_sub1": round(float((sub1_probs.argmax(axis=1) == sub2_probs.argmax(axis=1)).mean()), 4),
        }

    report = {
        "clean_models": [
            {
                "name": x["name"],
                "clean_oof_wf1": float(x["metrics"]["clean_oof_weighted_f1"]),
                "clean_oof_mf1": float(x["metrics"]["clean_oof_macro_f1"]),
                "clean_oof_acc": float(x["metrics"]["clean_oof_accuracy"]),
                "overexposed_oof_wf1": float(x["metrics"]["overexposed_oof_weighted_f1"]),
            }
            for x in loaded_clean
        ],
        "blend": {k: v for k, v in blend_info.items() if k != "weights_array"},
        "clean_ensemble_oof": {
            "weighted_f1": clean_ens_metrics["weighted_f1"],
            "macro_f1": clean_ens_metrics["macro_f1"],
            "accuracy": clean_ens_metrics["accuracy"],
            "per_class_f1": clean_ens_metrics["per_class_f1"],
            "confusion_matrix": clean_ens_metrics["confusion_matrix"],
            "overexposed_oof_wf1": clean_ens_ov_metrics["weighted_f1"],
        },
        "clean_multipliers": mult_clean,
        "submission_1_csv": str(sub1_path),
        "hedged_ensemble": hedged_report,
    }
    write_json_atomic(report, out_root / "ensemble_report.json")

    md = [
        "# Ensemble & Submission Report",
        "",
        "## Individual 5-Fold Models (8x TTA)",
        "",
        "| Model | Clean OOF WF1 | Clean Macro F1 | Clean Acc | Overexposed OOF WF1 | Blend Weight |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    w_map = report["blend"]["weights"]
    for row in report["clean_models"]:
        md.append(
            f"| `{row['name']}` | {row['clean_oof_wf1']:.4f} | {row['clean_oof_mf1']:.4f} | "
            f"{row['clean_oof_acc']:.4f} | {row['overexposed_oof_wf1']:.4f} | {w_map[row['name']]:.4f} |"
        )
    md.extend(
        [
            "",
            f"## Submission 1 — Clean Cross-Architecture Ensemble (`{blend_info['chosen']}`)",
            "",
            f"- **Clean OOF WF1**: `{clean_ens_metrics['weighted_f1']:.4f}` (nested-CV `{blend_info['nested_cv_wf1']:.4f}`)",
            f"- **Overexposed OOF WF1**: `{clean_ens_ov_metrics['weighted_f1']:.4f}`",
            f"- **Multipliers**: raw `{mult_clean['raw_oof_wf1']:.4f}` | nested-CV Powell `{mult_clean['best_powell']['nested_cv_wf1']:.4f}` | "
            f"nested-CV Nelder-Mead `{mult_clean['best_nelder_mead']['nested_cv_wf1']:.4f}` | applied=`{mult_clean['use_multipliers']}`",
            f"- **CSV**: `{sub1_path}`",
        ]
    )
    if hedged_report is not None:
        md.extend(
            [
                "",
                f"## Submission 2 — Hedged Ensemble (`{hedged_report['hedged_model']}`, alpha={hedged_report['chosen_alpha']:.2f})",
                "",
                f"- **Clean OOF WF1**: `{hedged_report['clean_oof_wf1']:.4f}`",
                f"- **Overexposed OOF WF1**: `{hedged_report['overexposed_oof_wf1']:.4f}`",
                f"- **Agreement with Sub 1**: `{hedged_report['agreement_with_sub1']:.4f}`",
                f"- **CSV**: `{sub2_path}`",
            ]
        )
    write_text_atomic("\n".join(md) + "\n", out_root / "ensemble_report.md")
    return report
