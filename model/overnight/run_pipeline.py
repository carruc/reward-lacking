"""Resumable overnight orchestrator: 4x5-fold baselines, ablations, TTA8 inference, ensembling, and stretch."""

from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.cleaning import DEFAULT_TRAIN_DIR
from data.dataset import preload_images
from model.overnight import CKPT_ROOT, OUT_ROOT, SUB_ROOT, write_json_atomic, write_text_atomic
from model.overnight.backbones import BASELINE_BACKBONE_ORDER
from model.overnight.distill import run_stretch_distill_and_pseudo
from model.overnight.ensemble import run_ensembling_and_submissions, select_clean_ensemble_models
from model.overnight.splits import ensure_splits
from model.overnight.trainer import OvernightTrainConfig, stitch_5fold_oof, train_overnight_fold
from model.overnight.tta import infer_model_test_tta8
from model.predict import DEFAULT_TEST_CSV, DEFAULT_TEST_DIR


def _log(msg: str, log_path: Path) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def update_pipeline_summary(out_root: Path = OUT_ROOT) -> None:
    """Write live ``summary.md`` summarizing completed folds and 5-fold OOF tables."""
    lines = ["# Overnight Run Summary (`submission-281126`)", ""]

    oof_rows: list[dict] = []
    for oof_path in sorted(out_root.glob("*/oof_metrics.json")):
        m = json.loads(oof_path.read_text(encoding="utf-8"))
        oof_rows.append(m)
    oof_rows.sort(key=lambda r: float(r["clean_oof_weighted_f1"]), reverse=True)

    lines.append(f"## Completed 5-Fold OOF Models ({len(oof_rows)})")
    lines.append("")
    if oof_rows:
        lines.extend(
            [
                "| Experiment | Backbone | Loss | Hedged | Clean OOF WF1 | Clean Macro F1 | Clean Acc | Overexposed OOF WF1 | Restored OV WF1 | Train Time |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in oof_rows:
            rest = r.get("overexposed_restored_oof_weighted_f1")
            rest_str = "—" if rest is None or (isinstance(rest, float) and np.isnan(rest)) else f"{rest:.4f}"
            lines.append(
                f"| `{r['experiment_name']}` | {r['backbone_key']} | {r['loss_type']} | "
                f"{'yes' if r['include_overexposed'] else 'no'} | **{r['clean_oof_weighted_f1']:.4f}** | "
                f"{r['clean_oof_macro_f1']:.4f} | {r['clean_oof_accuracy']:.4f} | "
                f"{r['overexposed_oof_weighted_f1']:.4f} | {rest_str} | {r['total_train_time_sec']/60:.1f}m |"
            )
    else:
        lines.append("No 5-fold experiments completed yet.")

    fold_rows: list[dict] = []
    for m_path in sorted(out_root.glob("*/fold*/metrics.json")):
        if "_smoke" in m_path.parts:
            continue
        fold_rows.append(json.loads(m_path.read_text(encoding="utf-8")))
    lines.extend(["", f"## Completed Individual Folds ({len(fold_rows)})", ""])
    if fold_rows:
        lines.extend(
            [
                "| Experiment | Fold | Best Ep | Clean TTA8 WF1 | OV Raw TTA8 WF1 | OV Rest TTA8 WF1 | VRAM (MB) | Time |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in fold_rows:
            lines.append(
                f"| `{r['experiment_name']}` | {r['fold']} | {r['best_epoch']} | "
                f"{r['clean_val_wf1_tta8']:.4f} | {r['overexposed_val_wf1_tta8']:.4f} | "
                f"{r['overexposed_restored_val_wf1_tta8']:.4f} | {r['peak_vram_mb']:.0f} | {r['train_time_sec']:.0f}s |"
            )

    write_text_atomic("\n".join(lines) + "\n", out_root / "summary.md")


def _safe_run_fold(
    cfg: OvernightTrainConfig,
    clean_df: pd.DataFrame,
    ov_df: pd.DataFrame,
    clean_images: torch.Tensor,
    ov_images: torch.Tensor,
    log_path: Path,
    force: bool = False,
) -> dict | None:
    try:
        res = train_overnight_fold(
            cfg=cfg,
            clean_df=clean_df,
            ov_df=ov_df,
            clean_images=clean_images,
            ov_images=ov_images,
            force=force,
        )
        update_pipeline_summary(cfg.out_root)
        _log(
            f"DONE {cfg.experiment_name} fold {cfg.fold} | best_ep={res['best_epoch']} "
            f"clean_tta8_wf1={res['clean_val_wf1_tta8']:.4f} "
            f"ov_raw_tta8_wf1={res['overexposed_val_wf1_tta8']:.4f} "
            f"vram={res['peak_vram_mb']:.0f}MB ({res['train_time_sec']:.1f}s)",
            log_path,
        )
        return res
    except Exception as exc:
        cfg.run_dir.mkdir(parents=True, exist_ok=True)
        (cfg.run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        _log(f"FAIL {cfg.experiment_name} fold {cfg.fold}: {exc!r} (saved error.txt)", log_path)
        return None
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_5fold_experiment(
    experiment_name: str,
    backbone_key: str,
    loss_type: str,
    include_overexposed: bool,
    clean_df: pd.DataFrame,
    ov_df: pd.DataFrame,
    clean_images: torch.Tensor,
    ov_images: torch.Tensor,
    log_path: Path,
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    num_workers: int = 6,
    out_root: Path = OUT_ROOT,
    ckpt_root: Path = CKPT_ROOT,
    force: bool = False,
) -> dict | None:
    exp_dir = out_root / experiment_name
    for fold in folds:
        cfg = OvernightTrainConfig(
            experiment_name=experiment_name,
            backbone_key=backbone_key,
            fold=fold,
            loss_type=loss_type,
            include_overexposed=include_overexposed,
            num_workers=num_workers,
            out_root=out_root,
            ckpt_root=ckpt_root,
        )
        _safe_run_fold(cfg, clean_df, ov_df, clean_images, ov_images, log_path, force=force)

    if all((exp_dir / f"fold{k}" / "val_clean_probs_tta8.npy").exists() for k in range(5)):
        oof = stitch_5fold_oof(exp_dir, clean_df=clean_df, ov_df=ov_df)
        update_pipeline_summary(out_root)
        _log(
            f"OOF {experiment_name} | clean_wf1={oof['clean_oof_weighted_f1']:.4f} "
            f"macro_f1={oof['clean_oof_macro_f1']:.4f} acc={oof['clean_oof_accuracy']:.4f} "
            f"ov_raw_wf1={oof['overexposed_oof_weighted_f1']:.4f}",
            log_path,
        )
        return oof
    _log(f"WARN {experiment_name} incomplete across 5 folds; skipping OOF stitch.", log_path)
    return None


def _confused_mean_f1(metrics: dict, classes: tuple[str, ...] = ("0", "6", "7")) -> float:
    pcf = metrics["clean_val_per_class_f1_tta8"]
    return float(np.mean([float(pcf[c]) for c in classes]))


def run_smoke_test(num_workers: int = 6) -> dict:
    """Run a 1+1 epoch smoke test on convnext_large Fold 0 to verify the full training+TTA8 loop."""
    smoke_out = OUT_ROOT / "_smoke"
    smoke_ckpt = CKPT_ROOT / "_smoke"
    clean_df, ov_df = ensure_splits()
    clean_images = preload_images(clean_df["id"].tolist(), DEFAULT_TRAIN_DIR)
    ov_images = preload_images(ov_df["id"].tolist(), DEFAULT_TRAIN_DIR)

    cfg = OvernightTrainConfig(
        experiment_name="smoke_convnext_large",
        backbone_key="convnext_large",
        fold=0,
        loss_type="ce",
        include_overexposed=True,
        stage1_epochs=1,
        stage2_epochs=1,
        stage2_warmup=1,
        patience=2,
        num_workers=num_workers,
        out_root=smoke_out,
        ckpt_root=smoke_ckpt,
    )
    res = train_overnight_fold(
        cfg=cfg,
        clean_df=clean_df,
        ov_df=ov_df,
        clean_images=clean_images,
        ov_images=ov_images,
        force=True,
    )
    print(json.dumps({"smoke_ok": True, "peak_vram_mb": res["peak_vram_mb"], "clean_val_wf1_tta8": res["clean_val_wf1_tta8"], "overexposed_val_wf1_tta8": res["overexposed_val_wf1_tta8"]}, indent=2), flush=True)
    return res


def run_pipeline(
    backbones: tuple[str, ...] = BASELINE_BACKBONE_ORDER,
    stretch_budget_hours: float = 16.0,
    skip_stretch: bool = False,
    num_workers: int = 6,
    out_root: Path = OUT_ROOT,
    ckpt_root: Path = CKPT_ROOT,
    sub_root: Path = SUB_ROOT,
    force: bool = False,
) -> dict:
    """Execute Phases 1-4 sequentially with crash-safe resumption."""
    t_start = time.perf_counter()
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "pipeline.log"

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    _log(f"Overnight pipeline start | device={gpu_name} | backbones={backbones}", log_path)

    # Phase 1: Splits & preloading
    clean_df, ov_df = ensure_splits()
    t_load = time.perf_counter()
    clean_images = preload_images(clean_df["id"].tolist(), DEFAULT_TRAIN_DIR)
    ov_images = preload_images(ov_df["id"].tolist(), DEFAULT_TRAIN_DIR)
    _log(
        f"Loaded clean={len(clean_images)} ({clean_images.nbytes / 1e6:.1f} MB) and "
        f"overexposed={len(ov_images)} ({ov_images.nbytes / 1e6:.1f} MB) in {time.perf_counter() - t_load:.1f}s",
        log_path,
    )

    # Phase 3A (Step 8): 4 x 5-fold clean baselines
    _log("=== Phase 3A: 4x 5-Fold Clean Baselines ===", log_path)
    baseline_oofs: dict[str, dict] = {}
    for bkey in backbones:
        exp_name = f"{bkey}__ce__clean"
        oof = _run_5fold_experiment(
            experiment_name=exp_name,
            backbone_key=bkey,
            loss_type="ce",
            include_overexposed=False,
            clean_df=clean_df,
            ov_df=ov_df,
            clean_images=clean_images,
            ov_images=ov_images,
            log_path=log_path,
            num_workers=num_workers,
            out_root=out_root,
            ckpt_root=ckpt_root,
            force=force,
        )
        if oof is not None:
            baseline_oofs[bkey] = oof

    if not baseline_oofs:
        raise RuntimeError("No baseline 5-fold experiments succeeded; cannot continue pipeline.")

    top_backbone = max(baseline_oofs, key=lambda k: float(baseline_oofs[k]["clean_oof_weighted_f1"]))
    top_ce_exp = f"{top_backbone}__ce__clean"
    top_ce_oof = baseline_oofs[top_backbone]
    _log(
        f"Top clean backbone: {top_backbone} (Clean OOF WF1={top_ce_oof['clean_oof_weighted_f1']:.4f}, "
        f"OV Raw WF1={top_ce_oof['overexposed_oof_weighted_f1']:.4f})",
        log_path,
    )

    # Phase 3B (Step 9): Focal Loss ablation on top backbone (Fold 0 screen -> optional Folds 1-4)
    _log(f"=== Phase 3B: Focal Loss Ablation on {top_backbone} ===", log_path)
    focal_exp = f"{top_backbone}__focal__clean"
    ce_f0 = json.loads((out_root / top_ce_exp / "fold0" / "metrics.json").read_text(encoding="utf-8"))
    focal_cfg0 = OvernightTrainConfig(
        experiment_name=focal_exp,
        backbone_key=top_backbone,
        fold=0,
        loss_type="focal",
        focal_gamma=1.75,
        include_overexposed=False,
        num_workers=num_workers,
        out_root=out_root,
        ckpt_root=ckpt_root,
    )
    focal_f0 = _safe_run_fold(focal_cfg0, clean_df, ov_df, clean_images, ov_images, log_path, force=force)

    winning_loss = "ce"
    if focal_f0 is not None:
        f0_pass = (float(focal_f0["clean_val_wf1_tta8"]) >= float(ce_f0["clean_val_wf1_tta8"]) - 0.003) or (
            _confused_mean_f1(focal_f0) > _confused_mean_f1(ce_f0)
        )
        _log(
            f"Focal Fold 0 screen: focal_wf1={focal_f0['clean_val_wf1_tta8']:.4f} vs "
            f"ce_wf1={ce_f0['clean_val_wf1_tta8']:.4f} | confused_f1={_confused_mean_f1(focal_f0):.4f} vs "
            f"{_confused_mean_f1(ce_f0):.4f} -> scale_to_5fold={f0_pass}",
            log_path,
        )
        if f0_pass:
            focal_oof = _run_5fold_experiment(
                experiment_name=focal_exp,
                backbone_key=top_backbone,
                loss_type="focal",
                include_overexposed=False,
                clean_df=clean_df,
                ov_df=ov_df,
                clean_images=clean_images,
                ov_images=ov_images,
                log_path=log_path,
                folds=(1, 2, 3, 4),
                num_workers=num_workers,
                out_root=out_root,
                ckpt_root=ckpt_root,
                force=force,
            )
            if focal_oof is not None and float(focal_oof["clean_oof_weighted_f1"]) > float(top_ce_oof["clean_oof_weighted_f1"]):
                winning_loss = "focal"
        write_json_atomic(
            {
                "backbone": top_backbone,
                "ce_fold0_wf1": float(ce_f0["clean_val_wf1_tta8"]),
                "focal_fold0_wf1": float(focal_f0["clean_val_wf1_tta8"]),
                "ce_fold0_confused_f1": round(_confused_mean_f1(ce_f0), 6),
                "focal_fold0_confused_f1": round(_confused_mean_f1(focal_f0), 6),
                "scaled_5fold": bool(f0_pass),
                "winning_loss": winning_loss,
            },
            out_root / "focal_ablation.json",
        )
    _log(f"Selected winning loss on {top_backbone}: {winning_loss}", log_path)

    # Phase 3C (Step 10): Hedging ablation on top backbone
    hedged_exp = f"{top_backbone}__{winning_loss}__hedged_gamma"
    _log(f"=== Phase 3C: Overexposed Hedging Ablation ({hedged_exp}) ===", log_path)
    hedged_oof = _run_5fold_experiment(
        experiment_name=hedged_exp,
        backbone_key=top_backbone,
        loss_type=winning_loss,
        include_overexposed=True,
        clean_df=clean_df,
        ov_df=ov_df,
        clean_images=clean_images,
        ov_images=ov_images,
        log_path=log_path,
        num_workers=num_workers,
        out_root=out_root,
        ckpt_root=ckpt_root,
        force=force,
    )
    if hedged_oof is not None:
        base_ref = top_ce_oof if winning_loss == "ce" else json.loads((out_root / f"{top_backbone}__focal__clean" / "oof_metrics.json").read_text())
        write_json_atomic(
            {
                "backbone": top_backbone,
                "loss": winning_loss,
                "clean_only_clean_oof_wf1": float(base_ref["clean_oof_weighted_f1"]),
                "clean_only_ov_oof_wf1": float(base_ref["overexposed_oof_weighted_f1"]),
                "hedged_clean_oof_wf1": float(hedged_oof["clean_oof_weighted_f1"]),
                "hedged_ov_oof_wf1": float(hedged_oof["overexposed_oof_weighted_f1"]),
                "delta_clean": round(float(hedged_oof["clean_oof_weighted_f1"]) - float(base_ref["clean_oof_weighted_f1"]), 6),
                "delta_overexposed": round(float(hedged_oof["overexposed_oof_weighted_f1"]) - float(base_ref["overexposed_oof_weighted_f1"]), 6),
            },
            out_root / "hedging_ablation.json",
        )

    # Phase 4A (Step 7): 8x Dihedral TTA Test Inference
    _log("=== Phase 4A: Preloading Test Set & Running 8x TTA Inference ===", log_path)
    sample_df = pd.read_csv(DEFAULT_TEST_CSV)
    test_images = preload_images(sample_df["id"].astype(str).tolist(), DEFAULT_TEST_DIR)
    _log(f"Loaded test={len(test_images)} ({test_images.nbytes / 1e9:.2f} GB)", log_path)

    # Discover all completed 5-fold experiments (clean sorted desc by OOF WF1 + hedged)
    completed_meta = []
    for p in sorted(out_root.glob("*/oof_metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if all((p.parent / f"fold{k}" / "metrics.json").exists() for k in range(5)):
            completed_meta.append(m)
    completed_meta.sort(key=lambda m: (bool(m["include_overexposed"]), -float(m["clean_oof_weighted_f1"])))

    for m in completed_meta:
        ename = m["experiment_name"]
        bkey = m["backbone_key"]
        _log(f"TTA8 test inference: {ename} ({bkey})", log_path)
        infer_model_test_tta8(
            experiment_dir=out_root / ename,
            ckpt_dir=ckpt_root / ename,
            experiment_name=ename,
            backbone_key=bkey,
            test_images=test_images,
            batch_size=128,
            force=force,
        )

    # Phase 4B (Steps 11, 12, 14): Ensemble optimization, nested-CV multipliers, Submissions 1 & 2
    _log("=== Phase 4B: Ensembling, Multipliers (Nested CV), & Submission Export ===", log_path)
    clean_models = select_clean_ensemble_models(out_root)
    ens_report = run_ensembling_and_submissions(
        out_root=out_root,
        sub_root=sub_root,
        test_csv=DEFAULT_TEST_CSV,
        clean_model_names=clean_models,
        hedged_model_name=hedged_exp if hedged_oof is not None else None,
    )
    _log(
        f"Submissions exported | Sub1 Clean OOF={ens_report['clean_ensemble_oof']['weighted_f1']:.4f} "
        f"(nested={ens_report['blend']['nested_cv_wf1']:.4f}) | "
        f"Sub2={(ens_report['hedged_ensemble']['clean_oof_wf1'] if ens_report.get('hedged_ensemble') else 'N/A')}",
        log_path,
    )

    # Phase 4C (Step 13 Stretch): KD + High-Confidence Pseudo-Labeling
    elapsed_h = (time.perf_counter() - t_start) / 3600.0
    if not skip_stretch and elapsed_h < stretch_budget_hours:
        _log(f"=== Phase 4C: Stretch KD & Pseudo-Labeling (elapsed={elapsed_h:.2f}h < {stretch_budget_hours:.1f}h) ===", log_path)
        stretch_res = run_stretch_distill_and_pseudo(
            clean_df=clean_df,
            ov_df=ov_df,
            clean_images=clean_images,
            ov_images=ov_images,
            test_images=test_images,
            base_ensemble_report=ens_report,
            out_root=out_root,
            ckpt_root=ckpt_root,
            sub_root=sub_root,
            test_csv=DEFAULT_TEST_CSV,
            start_time_sec=t_start,
            budget_hours=stretch_budget_hours,
        )
        _log(f"Stretch finished | updated_submissions={stretch_res.get('submissions_updated')}", log_path)
    else:
        _log(f"Skipping stretch (skip_stretch={skip_stretch}, elapsed={elapsed_h:.2f}h)", log_path)

    total_h = (time.perf_counter() - t_start) / 3600.0
    _log(f"Overnight pipeline COMPLETE in {total_h:.2f} hours.", log_path)
    return ens_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the overnight pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--backbones", nargs="+", choices=tuple(BASELINE_BACKBONE_ORDER), default=list(BASELINE_BACKBONE_ORDER))
    parser.add_argument("--stretch-budget-hours", type=float, default=16.0)
    parser.add_argument("--skip-stretch", action="store_true")
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    if args.smoke_test:
        run_smoke_test(num_workers=args.num_workers)
        return
    run_pipeline(
        backbones=tuple(args.backbones),
        stretch_budget_hours=args.stretch_budget_hours,
        skip_stretch=args.skip_stretch,
        num_workers=args.num_workers,
        force=args.force,
    )


if __name__ == "__main__":
    main()
