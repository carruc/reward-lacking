"""Publication-grade static Matplotlib figure exporters for training, OOF, test shift, and internal probes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
if "matplotlib.pyplot" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnostics import CLASS_SHORT_NAMES, FIGURES_DIR, NUM_CLASSES, PROBES_DIR
from diagnostics.external import compute_external_diagnostics, compute_shift_diagnostics, parse_history_csv
from diagnostics.index import discover_catalog, load_leaderboard, load_run_predictions, load_test_predictions

_PALETTE = [
    "#2563eb",
    "#dc2626",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#0891b2",
    "#db2777",
    "#4f46e5",
]


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fcfcfd",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
        }
    )


def _save_figure(fig: plt.Figure, save_path: Path | None, dpi: int = 240) -> list[Path]:
    saved: list[Path] = []
    if save_path is None:
        return saved
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    png_path = p.with_suffix(".png")
    pdf_path = p.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    saved.extend([png_path, pdf_path])
    return saved


def plot_training_curves(
    histories: dict[str, dict[str, Any]],
    title: str = "Training & Generalization Dynamics",
    save_path: Path | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot Loss, Validation WF1, Generalization Gap, and Learning Rate across runs."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    ax_loss, ax_wf1, ax_gap, ax_lr = axes.ravel()

    for idx, (label, hdata) in enumerate(histories.items()):
        color = _PALETTE[idx % len(_PALETTE)]
        epochs = hdata.get("epochs") or []
        if not epochs:
            continue
        xs = [e["epoch"] for e in epochs]
        tr_l = [e["train_loss"] for e in epochs]
        va_l = [e["val_loss"] for e in epochs]
        wf1 = [e["val_wf1"] for e in epochs]
        ov_wf1 = [e["ov_val_wf1"] for e in epochs]
        gap = [e["gen_gap"] for e in epochs]
        lr_max = [e["lr_max"] for e in epochs]

        ax_loss.plot(xs, va_l, color=color, linewidth=2.0, label=f"{label} (val)")
        ax_loss.plot(xs, tr_l, color=color, linewidth=1.2, linestyle="--", alpha=0.65, label=f"{label} (train)")

        ax_wf1.plot(xs, wf1, color=color, linewidth=2.0, marker="o", markersize=3.2, label=label)
        if any(v is not None for v in ov_wf1):
            ax_wf1.plot(xs, ov_wf1, color=color, linewidth=1.2, linestyle=":", alpha=0.8, label=f"{label} (OV)")

        ax_gap.plot(xs, gap, color=color, linewidth=1.8, label=label)
        if any(v is not None and v > 0 for v in lr_max):
            ax_lr.plot(xs, lr_max, color=color, linewidth=1.8, label=label)

        for trans_ep in (hdata.get("summary") or {}).get("stage_transitions", []):
            for ax in (ax_loss, ax_wf1, ax_gap):
                ax.axvline(trans_ep - 0.5, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.6)

    ax_loss.set_title("Cross-Entropy Loss (Val Solid / Train Dashed)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(fontsize=7.5, ncol=2, frameon=True)

    ax_wf1.set_title("Validation Weighted F1")
    ax_wf1.set_xlabel("Epoch")
    ax_wf1.set_ylabel("Weighted F1")
    ax_wf1.legend(fontsize=7.8, frameon=True)

    ax_gap.axhline(0.0, color="#0f172a", linewidth=0.9, alpha=0.6)
    ax_gap.set_title("Generalization Gap (Val Loss - Train Loss)")
    ax_gap.set_xlabel("Epoch")
    ax_gap.set_ylabel("Loss Gap")

    ax_lr.set_title("Peak Learning Rate Schedule")
    ax_lr.set_xlabel("Epoch")
    ax_lr.set_ylabel("Learning Rate")
    if ax_lr.lines:
        ax_lr.set_yscale("log")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig, axes


def plot_calibration_and_entropy(
    ext_diag: dict[str, Any],
    title: str = "Calibration, Confidence & Entropy Diagnostics",
    save_path: Path | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot Reliability Diagram (raw vs T*), Correct-vs-Wrong Confidence, and Per-Class Entropy."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    ax_rel, ax_conf, ax_ent = axes

    cal = ext_diag["calibration"]
    raw_bins = [b for b in cal["bins"] if b["count"] > 0 and b["accuracy"] is not None]
    scl_bins = [b for b in cal["scaled_bins"] if b["count"] > 0 and b["accuracy"] is not None]

    ax_rel.plot([0, 1], [0, 1], "--", color="#64748b", linewidth=1.2, label="Perfect Calibration")
    if raw_bins:
        ax_rel.plot(
            [b["mean_conf"] for b in raw_bins],
            [b["accuracy"] for b in raw_bins],
            "o-",
            color="#2563eb",
            linewidth=2.0,
            label=f"Raw (ECE={cal['ece']:.4f})",
        )
    if scl_bins:
        ax_rel.plot(
            [b["mean_conf"] for b in scl_bins],
            [b["accuracy"] for b in scl_bins],
            "s--",
            color="#059669",
            linewidth=1.8,
            label=f"Temp T*={cal['optimal_temperature']:.2f} (ECE={cal['scaled_ece']:.4f})",
        )
    ax_rel.set_xlim(0.0, 1.02)
    ax_rel.set_ylim(0.0, 1.02)
    ax_rel.set_xlabel("Predicted Confidence")
    ax_rel.set_ylabel("Empirical Accuracy")
    ax_rel.set_title(f"Reliability Diagram (Brier={cal['brier_score']:.4f})")
    ax_rel.legend(fontsize=8, loc="upper left")

    cw = cal["correct_vs_wrong"]
    for subset_key, lbl, color in (
        ("correct", f"Correct (n={cw['correct']['count']}, mu={cw['correct']['mean_conf']:.3f})", "#059669"),
        ("wrong", f"Wrong (n={cw['wrong']['count']}, mu={cw['wrong']['mean_conf']:.3f})", "#dc2626"),
    ):
        hist = cw[subset_key]["conf_hist"]
        edges = np.asarray(hist["edges"], dtype=float)
        dens = np.asarray(hist["density"], dtype=float)
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = edges[1:] - edges[:-1]
        ax_conf.bar(centers, dens, width=widths * 0.9, alpha=0.45, color=color, edgecolor=color, label=lbl)
    ax_conf.set_xlabel("Top-1 Confidence")
    ax_conf.set_ylabel("Density")
    ax_conf.set_title("Confidence: Correct vs Misclassified")
    ax_conf.legend(fontsize=8)

    rows = ext_diag["per_class"]["per_class_table"]
    x_pos = np.arange(len(rows))
    ents = [float(r["mean_entropy"] or 0.0) for r in rows]
    f1s = [float(r["f1"]) for r in rows]
    bars = ax_ent.bar(x_pos, ents, color="#7c3aed", alpha=0.78, label="Mean Entropy (nats)")
    ax_ent.set_xticks(x_pos)
    ax_ent.set_xticklabels([r["short_name"] for r in rows], rotation=35, ha="right", fontsize=8)
    ax_ent.set_ylabel("Shannon Entropy (nats)")
    ax_ent.set_title("Per-Class Entropy & F1")
    ax_ent2 = ax_ent.twinx()
    ax_ent2.plot(x_pos, f1s, "o-", color="#d97706", linewidth=1.8, label="Class F1")
    ax_ent2.set_ylim(0.0, 1.05)
    ax_ent2.set_ylabel("Class F1")
    ax_ent2.spines["top"].set_visible(False)
    _ = bars

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig, axes


def plot_per_class_diagnostics(
    ext_diag: dict[str, Any],
    compare_per_class: dict[str, dict[str, Any]] | None = None,
    title: str = "Per-Class Performance & Confusion Structure",
    save_path: Path | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot 10x10 row-normalized Confusion Matrix alongside per-class F1 bars."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax_cm, ax_f1 = axes

    pc = ext_diag["per_class"]
    cm = np.asarray(pc["confusion_matrix"], dtype=int)
    cm_norm = np.asarray(pc["confusion_matrix_norm"], dtype=float)
    im = ax_cm.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    labels = list(CLASS_SHORT_NAMES[: len(cm)])
    ax_cm.set_xticks(range(len(labels)))
    ax_cm.set_xticklabels(labels, rotation=38, ha="right", fontsize=8)
    ax_cm.set_yticks(range(len(labels)))
    ax_cm.set_yticklabels(labels, fontsize=8)
    ax_cm.set_xlabel("Predicted Class")
    ax_cm.set_ylabel("True Class")
    ax_cm.set_title(f"Row-Normalized Confusion (WF1={pc['weighted_f1']:.4f}, Acc={pc['accuracy']:.4f})")
    ax_cm.grid(False)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm_norm[i, j]
            cnt = cm[i, j]
            if cnt == 0:
                continue
            txt_color = "white" if val > 0.52 else "#0f172a"
            ax_cm.text(j, i, f"{100 * val:.0f}%\n({cnt})", ha="center", va="center", fontsize=6.8, color=txt_color)
    fig.colorbar(im, ax=ax_cm, fraction=0.042, pad=0.03)

    rows = pc["per_class_table"]
    y_pos = np.arange(len(rows))
    if compare_per_class and len(compare_per_class) >= 1:
        n_models = len(compare_per_class)
        h = 0.78 / max(1, n_models)
        for m_idx, (m_name, m_pc) in enumerate(compare_per_class.items()):
            f1_vals = [float(m_pc["per_class_f1"].get(str(c), 0.0)) for c in range(len(rows))]
            offset = (m_idx - (n_models - 1) / 2.0) * h
            ax_f1.barh(y_pos + offset, f1_vals, height=h * 0.92, color=_PALETTE[m_idx % len(_PALETTE)], label=m_name)
    else:
        f1_vals = [float(r["f1"]) for r in rows]
        prec_vals = [float(r["precision"]) for r in rows]
        rec_vals = [float(r["recall"]) for r in rows]
        ax_f1.barh(y_pos - 0.22, f1_vals, height=0.26, color="#2563eb", label="F1")
        ax_f1.barh(y_pos + 0.05, prec_vals, height=0.22, color="#059669", alpha=0.8, label="Precision")
        ax_f1.barh(y_pos + 0.28, rec_vals, height=0.22, color="#d97706", alpha=0.8, label="Recall")

    ax_f1.set_yticks(y_pos)
    ax_f1.set_yticklabels([f"{r['short_name']} (n={r['support']})" for r in rows], fontsize=8.5)
    ax_f1.invert_yaxis()
    ax_f1.set_xlim(0.0, 1.05)
    ax_f1.set_xlabel("Score")
    ax_f1.set_title("Per-Class F1 Comparison")
    ax_f1.legend(fontsize=8, loc="lower right")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig, axes


def plot_test_shift_and_lb(
    shift_diag: dict[str, Any],
    lb_entries: list[dict[str, Any]],
    title: str = "Public Test Distribution Shift & Leaderboard Trajectory",
    save_path: Path | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot Clean vs Public Test class shift, confidence shift, and Local CV vs Public LB progression."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    ax_cls, ax_conf, ax_lb = axes

    rows = shift_diag["class_shift_table"]
    x = np.arange(len(rows))
    w = 0.27
    ax_cls.bar(x - w, [100 * r["clean_gt_share"] for r in rows], width=w, color="#64748b", label="Clean GT")
    ax_cls.bar(x, [100 * r["clean_oof_share"] for r in rows], width=w, color="#2563eb", label="Clean OOF Pred")
    ax_cls.bar(x + w, [100 * r["test_pred_share"] for r in rows], width=w, color="#d97706", label="Public Test Pred")
    ax_cls.set_xticks(x)
    ax_cls.set_xticklabels([f"C{r['class_id']}" for r in rows], fontsize=8.5)
    ax_cls.set_ylabel("Class Share (%)")
    div = shift_diag["divergences_vs_oof"]
    ax_cls.set_title(f"Class Share Shift (TV={div['tv_distance']:.4f}, JS={div['js_divergence']:.4f})")
    ax_cls.legend(fontsize=8)

    series_defs = [
        ("Clean OOF", shift_diag["clean_distribution"], "#2563eb"),
        ("Public Test", shift_diag["test_distribution"], "#d97706"),
    ]
    if shift_diag.get("overexposed_distribution"):
        series_defs.append(("Overexposed OOF", shift_diag["overexposed_distribution"], "#dc2626"))

    for lbl, dist, col in series_defs:
        hist = dist["histograms"]["confidence"]
        edges = np.asarray(hist["edges"], dtype=float)
        dens = np.asarray(hist["density"], dtype=float)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax_conf.plot(centers, dens, linewidth=2.0, color=col, label=f"{lbl} (mu={dist['confidence']['mean']:.3f})")
        ax_conf.fill_between(centers, dens, alpha=0.14, color=col)
    ax_conf.set_xlabel("Top-1 Confidence")
    ax_conf.set_ylabel("Density")
    ax_conf.set_title("Confidence Shift: Clean vs Public Test")
    ax_conf.legend(fontsize=8)

    pts = [e for e in lb_entries if e.get("local_cv_wf1") is not None and e.get("public_lb") is not None]
    if pts:
        cvs = [float(e["local_cv_wf1"]) for e in pts]
        lbs = [float(e["public_lb"]) for e in pts]
        lo = min(min(cvs), min(lbs)) - 0.008
        hi = max(max(cvs), max(lbs)) + 0.008
        ax_lb.plot([lo, hi], [lo, hi], "--", color="#94a3b8", linewidth=1.2, label="CV = LB")
        ax_lb.plot(cvs, lbs, "-", color="#2563eb", alpha=0.55, linewidth=1.5)
        ax_lb.scatter(cvs, lbs, s=75, color="#2563eb", zorder=4)
        for idx, e in enumerate(pts):
            ax_lb.annotate(
                f"Sub {idx + 1}\n({e['public_lb']:.4f})",
                (float(e["local_cv_wf1"]), float(e["public_lb"])),
                textcoords="offset points",
                xytext=(6, -4 if idx == 0 else 6),
                fontsize=8,
            )
        ax_lb.set_xlim(lo, hi)
        ax_lb.set_ylim(lo, hi)
    ax_lb.set_xlabel("Local CV Weighted F1")
    ax_lb.set_ylabel("Public Leaderboard WF1")
    ax_lb.set_title("CV vs Public LB Progression")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig, axes


def plot_internal_profile(
    probes: list[dict[str, Any]],
    title: str = "Internal Layer-Wise Mechanics Across Depth",
    save_path: Path | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Compare activation stats, gradient flow, parameter spectra, and drift/rank across probed checkpoints."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8))
    ax_act, ax_grad, ax_spec, ax_extra = axes.ravel()

    has_drift = any(bool(p.get("overexposed_drift")) for p in probes)

    for idx, p in enumerate(probes):
        col = _PALETTE[idx % len(_PALETTE)]
        label = p.get("run_id") or p.get("probe_id") or f"probe_{idx}"

        acts = p.get("activations") or []
        if acts:
            xs = np.linspace(0.0, 1.0, len(acts))
            ax_act.plot(xs, [a.get("rms") or 0.0 for a in acts], "o-", color=col, linewidth=1.8, markersize=3.5, label=f"{label} RMS")
            ax_act.plot(
                xs,
                [a.get("dead_frac") or 0.0 for a in acts],
                "--",
                color=col,
                alpha=0.6,
                linewidth=1.3,
                label=f"{label} Dead",
            )

        layers = p.get("layers") or []
        grad_pairs = [(i, lyr.get("grad_rms")) for i, lyr in enumerate(layers) if lyr.get("grad_rms") and lyr["grad_rms"] > 0]
        if grad_pairs:
            gxs = [i / max(1, len(layers) - 1) for i, _ in grad_pairs]
            gvals = [v for _, v in grad_pairs]
            ax_grad.plot(gxs, gvals, "o-", color=col, linewidth=1.8, markersize=3.2, label=label)

        spec_pairs = [(i, lyr.get("spectral_norm")) for i, lyr in enumerate(layers) if lyr.get("spectral_norm")]
        if spec_pairs:
            sxs = [i / max(1, len(layers) - 1) for i, _ in spec_pairs]
            svals = [v for _, v in spec_pairs]
            ax_spec.plot(sxs, svals, "s-", color=col, linewidth=1.8, markersize=3.2, label=label)

        if has_drift:
            drift = p.get("overexposed_drift") or []
            if drift:
                dxs = np.linspace(0.0, 1.0, len(drift))
                ax_extra.plot(dxs, [d.get("mean_shift") or 0.0 for d in drift], "o-", color=col, linewidth=1.8, label=label)
        else:
            sv = (p.get("representation") or {}).get("singular_values_norm") or []
            if sv:
                er = (p.get("representation") or {}).get("effective_rank")
                ax_extra.plot(range(1, len(sv) + 1), sv, "o-", color=col, linewidth=1.8, label=f"{label} (eff_rank={er})")

    ax_act.set_title("Activation RMS (Solid) & Dead Fraction (Dashed)")
    ax_act.set_xlabel("Normalized Depth (0=Input, 1=Head)")
    ax_act.set_ylabel("Value")
    if ax_act.lines:
        ax_act.legend(fontsize=7.2, frameon=True)

    ax_grad.set_title("Gradient Flow RMS Across Depth (Log Scale)")
    ax_grad.set_xlabel("Normalized Depth")
    ax_grad.set_ylabel("Gradient RMS")
    if ax_grad.lines:
        ax_grad.set_yscale("log")
        ax_grad.legend(fontsize=7.5, frameon=True)

    ax_spec.set_title("Layer Matrix Spectral Norm (Largest Singular Value)")
    ax_spec.set_xlabel("Normalized Depth")
    ax_spec.set_ylabel("Spectral Norm ||W||_2")
    if ax_spec.lines:
        ax_spec.legend(fontsize=7.5, frameon=True)

    if has_drift:
        ax_extra.axhline(0.75, color="#dc2626", linestyle=":", linewidth=1.1, label="0.75 sigma alert")
        ax_extra.set_title("Clean -> Overexposed Activation Mean Shift")
        ax_extra.set_xlabel("Normalized Depth")
        ax_extra.set_ylabel("Normalized Shift (sigma)")
    else:
        ax_extra.set_title("Pre-Logits Singular Value Spectrum")
        ax_extra.set_xlabel("Singular Mode Index")
        ax_extra.set_ylabel("Normalized s_i / s_0")
        if ax_extra.lines:
            ax_extra.set_yscale("log")
    if ax_extra.lines:
        ax_extra.legend(fontsize=7.5, frameon=True)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig, axes


def _pick_default_history_runs(catalog: dict[str, Any]) -> list[dict[str, Any]]:
    runs = [r for r in catalog["runs"] if r.get("has_history")]
    preferred = [
        "overnight_281126/convnext_large__ce__hedged_gamma/fold0",
        "overnight_281126/convnext_large__ce__clean/fold0",
        "overnight_281126/dinov2_vitl14__ce__clean/fold0",
        "overnight_281126/eva02_large__ce__clean/fold0",
        "overnight_281126/swin_large__ce__clean/fold0",
    ]
    by_id = {r["id"]: r for r in runs}
    chosen = [by_id[rid] for rid in preferred if rid in by_id]
    if chosen:
        return chosen
    runs.sort(key=lambda r: float(r.get("clean_wf1") or 0.0), reverse=True)
    return runs[:4]


def export_default_figures(out_dir: Path = FIGURES_DIR) -> list[Path]:
    """Generate the full report-ready diagnostic figure bundle from discovered artifacts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = discover_catalog(save=False)
    generated: list[Path] = []

    # 1. Training curves
    hist_runs = _pick_default_history_runs(catalog)
    if hist_runs:
        histories = {}
        for r in hist_runs:
            hpath = Path(r["paths"]["history"])
            if not hpath.is_absolute():
                hpath = Path(__file__).resolve().parents[1] / hpath
            histories[r["label"]] = parse_history_csv(hpath)
        fig, _ = plot_training_curves(histories, save_path=out_dir / "01_training_curves")
        plt.close(fig)
        generated.extend([out_dir / "01_training_curves.png", out_dir / "01_training_curves.pdf"])

    # 2 & 3. Calibration, entropy, confusion & per-class F1 on best clean-eval run
    eval_runs = [r for r in catalog["runs"] if r.get("has_clean_eval")]
    eval_runs.sort(
        key=lambda r: (1 if r["kind"] in ("ensemble", "overnight_oof") else 0, float(r.get("clean_wf1") or 0.0)),
        reverse=True,
    )
    if eval_runs:
        best_run = eval_runs[0]
        pred_pack = load_run_predictions(catalog, best_run["id"], split="clean")
        ext_diag = compute_external_diagnostics(
            probs=pred_pack["probs"],
            y_true=pred_pack["y_true"],
            logits=pred_pack["logits"],
            sample_ids=pred_pack["ids"],
            sky_med=pred_pack["sky_med"],
            std_gray=pred_pack["std_gray"],
        )
        fig, _ = plot_calibration_and_entropy(
            ext_diag,
            title=f"Calibration & Entropy — {best_run['label']}",
            save_path=out_dir / "02_calibration_entropy",
        )
        plt.close(fig)
        generated.extend([out_dir / "02_calibration_entropy.png", out_dir / "02_calibration_entropy.pdf"])

        compare_map = {best_run["label"]: ext_diag["per_class"]}
        for r in eval_runs[1:]:
            if r["kind"] in ("overnight_oof", "ensemble"):
                p2 = load_run_predictions(catalog, r["id"], split="clean")
                ext2 = compute_external_diagnostics(p2["probs"], p2["y_true"], logits=p2["logits"])
                compare_map[r["label"]] = ext2["per_class"]
            if len(compare_map) >= 3:
                break

        fig, _ = plot_per_class_diagnostics(
            ext_diag,
            compare_per_class=compare_map,
            title=f"Confusion & Per-Class F1 — {best_run['label']}",
            save_path=out_dir / "03_per_class_confusion",
        )
        plt.close(fig)
        generated.extend([out_dir / "03_per_class_confusion.png", out_dir / "03_per_class_confusion.pdf"])

        # 4. Public test shift & leaderboard progression
        test_runs = [r for r in eval_runs if r.get("has_test_preds")]
        if test_runs:
            trun = test_runs[0]
            t_clean = load_run_predictions(catalog, trun["id"], split="clean")
            t_test = load_test_predictions(catalog, trun["id"])
            t_ov = load_run_predictions(catalog, trun["id"], split="overexposed") if trun.get("has_ov_eval") else None
            shift_diag = compute_shift_diagnostics(
                clean_probs=t_clean["probs"],
                test_probs=t_test["probs"],
                clean_y=t_clean["y_true"],
                ov_probs=t_ov["probs"] if t_ov else None,
                ov_y=t_ov["y_true"] if t_ov else None,
                test_ids=t_test["ids"],
            )
            lb = load_leaderboard()
            fig, _ = plot_test_shift_and_lb(
                shift_diag,
                lb,
                title=f"Public Test Shift & LB Progression — {trun['label']}",
                save_path=out_dir / "04_test_shift_lb",
            )
            plt.close(fig)
            generated.extend([out_dir / "04_test_shift_lb.png", out_dir / "04_test_shift_lb.pdf"])

    # 5. Internal profile from cached probes
    probe_files = sorted(PROBES_DIR.glob("*.json"))[:3]
    if probe_files:
        probes = [json.loads(p.read_text(encoding="utf-8")) for p in probe_files]
        fig, _ = plot_internal_profile(probes, save_path=out_dir / "05_internal_profile")
        plt.close(fig)
        generated.extend([out_dir / "05_internal_profile.png", out_dir / "05_internal_profile.pdf"])

    return generated


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``uv run export-diagnostic-figures``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)
    files = export_default_figures(out_dir=args.out_dir)
    print(f"[plots] exported {len(files)} file(s) to {args.out_dir}:", flush=True)
    for f in files:
        print(f"  - {f}", flush=True)


if __name__ == "__main__":
    main()
