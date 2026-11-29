"""Full-resolution, full-hedged runner (VM training/inference + local ensembling)."""

from __future__ import annotations

import argparse
import gc
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.cleaning import DEFAULT_CLEAN_FOLDS, DEFAULT_TRAIN_DIR
from data.dataset import preload_images
from eval.metrics import compute_classification_metrics
from model.overnight import NUM_CLASSES, REPO_ROOT, SUB_ROOT, write_json_atomic, write_text_atomic
from model.overnight.backbones import FULLRES_BACKBONE_ORDER, build_backbone
from model.overnight.ensemble import (
    _blend_predictions,
    fast_weighted_f1,
    fit_class_multipliers_nested_cv,
    optimize_ensemble_with_nested_cv,
)
from model.overnight.splits import DEFAULT_OVEREXPOSED_FOLDS, ensure_splits
from model.overnight.trainer import OvernightTrainConfig, stitch_5fold_oof, train_overnight_fold
from model.overnight.tta import (
    average_fold_test_tta8_dual,
    infer_fold_test_tta8_dual,
    infer_model_test_tta8_dual,
    save_npy_atomic,
)
from model.predict import DEFAULT_TEST_CSV, DEFAULT_TEST_DIR, write_and_verify_submission

FULLRES_OUT_ROOT = REPO_ROOT / "artifacts" / "overnight_291126"
FULLRES_CKPT_ROOT = REPO_ROOT / "artifacts" / "checkpoints" / "overnight_291126"
PREV_CLEAN_OUT_ROOT = REPO_ROOT / "artifacts" / "overnight_281126"
PREV_CLEAN_MODELS = (
    "convnext_large__ce__clean",
    "dinov2_vitl14__ce__clean",
    "eva02_large__ce__clean",
    "swin_large__ce__clean",
)


def cache_fullres_models(backbones: tuple[str, ...] = FULLRES_BACKBONE_ORDER) -> None:
    """Pre-download and verify all full-resolution pretrained backbones."""
    for key in backbones:
        t0 = time.perf_counter()
        print(f"[cache] loading {key}...", flush=True)
        model, mean, std = build_backbone(key, pretrained=True, grad_checkpointing=False)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[cache] {key}: {n_params:,} params | mean={mean} std={std} ({time.perf_counter() - t0:.1f}s)", flush=True)
        del model
        gc.collect()


def train_fullres_hedged_fold(
    backbone_key: str,
    fold: int,
    out_root: Path = FULLRES_OUT_ROOT,
    ckpt_root: Path = FULLRES_CKPT_ROOT,
    num_workers: int = 4,
    force: bool = False,
) -> dict:
    """Train one full-resolution hedged fold with test-calibrated photometric jitter."""
    clean_df, ov_df = ensure_splits()
    clean_images = preload_images(clean_df["id"].tolist(), DEFAULT_TRAIN_DIR)
    ov_images = preload_images(ov_df["id"].tolist(), DEFAULT_TRAIN_DIR)

    exp_name = f"{backbone_key}__ce__hedged_gamma"
    cfg = OvernightTrainConfig(
        experiment_name=exp_name,
        backbone_key=backbone_key,
        fold=fold,
        loss_type="ce",
        include_overexposed=True,
        restore_mode="gamma",
        overexposed_weight=0.4,
        photo_profile="test_calibrated",
        num_workers=num_workers,
        out_root=out_root,
        ckpt_root=ckpt_root,
    )
    res = train_overnight_fold(
        cfg=cfg,
        clean_df=clean_df,
        ov_df=ov_df,
        clean_images=clean_images,
        ov_images=ov_images,
        force=force,
    )
    return res


def stitch_and_infer_backbone(
    backbone_key: str,
    out_root: Path = FULLRES_OUT_ROOT,
    ckpt_root: Path = FULLRES_CKPT_ROOT,
    infer_batch_size: int = 64,
    force: bool = False,
) -> dict:
    """Stitch 5-fold OOF metrics, run dual raw+condrestore 8x TTA test inference, and pack sync tar."""
    clean_df, ov_df = ensure_splits()
    exp_name = f"{backbone_key}__ce__hedged_gamma"
    exp_dir = out_root / exp_name
    ckpt_dir = ckpt_root / exp_name

    oof = stitch_5fold_oof(exp_dir, clean_df=clean_df, ov_df=ov_df)
    print(
        f"[OOF] {exp_name} | clean_wf1={oof['clean_oof_weighted_f1']:.4f} "
        f"macro={oof['clean_oof_macro_f1']:.4f} acc={oof['clean_oof_accuracy']:.4f} "
        f"ov_raw={oof['overexposed_oof_weighted_f1']:.4f} "
        f"ov_restored={oof['overexposed_restored_oof_weighted_f1']:.4f}",
        flush=True,
    )

    sample_df = pd.read_csv(DEFAULT_TEST_CSV)
    test_images = preload_images(sample_df["id"].astype(str).tolist(), DEFAULT_TEST_DIR)
    infer_model_test_tta8_dual(
        experiment_dir=exp_dir,
        ckpt_dir=ckpt_dir,
        experiment_name=exp_name,
        backbone_key=backbone_key,
        test_images=test_images,
        batch_size=infer_batch_size,
        force=force,
    )

    tar_path = out_root / f"sync_{backbone_key}.tar.gz"
    tmp_tar = out_root / f"sync_{backbone_key}.tmp.tar.gz"
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for fpath in sorted(exp_dir.rglob("*")):
            if not fpath.is_file():
                continue
            if fpath.suffix == ".pt" or ".tmp" in fpath.name:
                continue
            tf.add(fpath, arcname=str(fpath.relative_to(out_root)))
    tmp_tar.replace(tar_path)
    print(f"[sync] packed {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return oof


def infer_and_pack_fold(
    backbone_key: str,
    fold: int,
    out_root: Path = FULLRES_OUT_ROOT,
    ckpt_root: Path = FULLRES_CKPT_ROOT,
    infer_batch_size: int = 128,
    force: bool = False,
    delete_ckpt: bool = True,
) -> Path:
    """Run single-fold dual 8x TTA test inference, pack compact fold archive, and drop VM checkpoint."""
    exp_name = f"{backbone_key}__ce__hedged_gamma"
    exp_dir = out_root / exp_name
    ckpt_dir = ckpt_root / exp_name
    sample_df = pd.read_csv(DEFAULT_TEST_CSV)
    test_images = preload_images(sample_df["id"].astype(str).tolist(), DEFAULT_TEST_DIR)

    infer_fold_test_tta8_dual(
        experiment_dir=exp_dir,
        ckpt_dir=ckpt_dir,
        experiment_name=exp_name,
        backbone_key=backbone_key,
        test_images=test_images,
        fold=fold,
        batch_size=infer_batch_size,
        force=force,
    )

    fold_dir = exp_dir / f"fold{fold}"
    if not fold_dir.exists():
        raise FileNotFoundError(f"Missing trained fold directory: {fold_dir}")

    tar_path = out_root / f"sync_{backbone_key}_fold{fold}.tar.gz"
    tmp_tar = out_root / f"sync_{backbone_key}_fold{fold}.tmp.tar.gz"
    pack_files: list[Path] = [
        p for p in sorted(fold_dir.rglob("*")) if p.is_file() and p.suffix != ".pt" and ".tmp" not in p.name
    ]
    for suffix in (
        f"fold{fold}_test_probs.npy",
        f"fold{fold}_test_logits.npy",
        f"fold{fold}_test_probs_condrestore.npy",
        f"fold{fold}_test_logits_condrestore.npy",
    ):
        fpath = exp_dir / suffix
        if not fpath.exists():
            raise FileNotFoundError(f"Missing fold inference output: {fpath}")
        pack_files.append(fpath)

    with tarfile.open(tmp_tar, "w:gz") as tf:
        for fpath in pack_files:
            tf.add(fpath, arcname=str(fpath.relative_to(out_root)))
    tmp_tar.replace(tar_path)
    print(f"[sync] packed {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    if delete_ckpt:
        ckpt_path = ckpt_dir / f"{exp_name}__fold{fold}.pt"
        ckpt_path.unlink(missing_ok=True)
    return tar_path


def stitch_backbone_local(
    backbone_key: str,
    out_root: Path = FULLRES_OUT_ROOT,
    clean_folds_csv: Path = DEFAULT_CLEAN_FOLDS,
    ov_folds_csv: Path = DEFAULT_OVEREXPOSED_FOLDS,
) -> dict:
    """Stitch 5-fold OOF metrics and average 5-fold dual test TTA arrays locally on CPU."""
    clean_df, ov_df = ensure_splits(clean_folds_path=clean_folds_csv, overexposed_folds_path=ov_folds_csv)
    exp_name = f"{backbone_key}__ce__hedged_gamma"
    exp_dir = out_root / exp_name

    oof = stitch_5fold_oof(exp_dir, clean_df=clean_df, ov_df=ov_df)
    average_fold_test_tta8_dual(exp_dir)
    print(
        f"[OOF] {exp_name} | clean_wf1={oof['clean_oof_weighted_f1']:.4f} "
        f"macro={oof['clean_oof_macro_f1']:.4f} acc={oof['clean_oof_accuracy']:.4f} "
        f"ov_raw={oof['overexposed_oof_weighted_f1']:.4f} "
        f"ov_restored={oof['overexposed_restored_oof_weighted_f1']:.4f}",
        flush=True,
    )
    return oof


def fold_done_locally(backbone_key: str, fold: int, out_root: Path = FULLRES_OUT_ROOT) -> bool:
    """Return True when all 9 per-fold OOF and dual 8x TTA test files exist locally."""
    edir = out_root / f"{backbone_key}__ce__hedged_gamma"
    fdir = edir / f"fold{fold}"
    req = (
        fdir / "metrics.json",
        fdir / "val_clean_probs_tta8.npy",
        fdir / "val_clean_logits_tta8.npy",
        fdir / "val_overexposed_probs_tta8.npy",
        fdir / "val_overexposed_restored_probs_tta8.npy",
        edir / f"fold{fold}_test_probs.npy",
        edir / f"fold{fold}_test_logits.npy",
        edir / f"fold{fold}_test_probs_condrestore.npy",
        edir / f"fold{fold}_test_logits_condrestore.npy",
    )
    return all(p.exists() for p in req)


def run_local_backbone(
    backbone_key: str,
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    out_root: Path = FULLRES_OUT_ROOT,
    ckpt_root: Path = FULLRES_CKPT_ROOT,
    num_workers: int = 2,
    infer_batch_size: int = 32,
    force: bool = False,
    delete_ckpt: bool = True,
    stitch_if_complete: bool = True,
) -> dict | None:
    """Train and run dual 8x TTA test inference locally/on-VM for selected folds of a backbone."""
    exp_name = f"{backbone_key}__ce__hedged_gamma"
    exp_dir = out_root / exp_name
    ckpt_dir = ckpt_root / exp_name

    pending_folds = [f for f in folds if force or not fold_done_locally(backbone_key, f, out_root=out_root)]
    if pending_folds:
        clean_df, ov_df = ensure_splits()
        clean_images = preload_images(clean_df["id"].tolist(), DEFAULT_TRAIN_DIR)
        ov_images = preload_images(ov_df["id"].tolist(), DEFAULT_TRAIN_DIR)
        test_images: torch.Tensor | None = None

        for fold in folds:
            if not force and fold_done_locally(backbone_key, fold, out_root=out_root):
                print(f"[local] {backbone_key} fold {fold}: already complete, skipping.", flush=True)
                continue

            cfg = OvernightTrainConfig(
                experiment_name=exp_name,
                backbone_key=backbone_key,
                fold=fold,
                loss_type="ce",
                include_overexposed=True,
                restore_mode="gamma",
                overexposed_weight=0.4,
                photo_profile="test_calibrated",
                num_workers=num_workers,
                out_root=out_root,
                ckpt_root=ckpt_root,
            )
            res = train_overnight_fold(
                cfg=cfg,
                clean_df=clean_df,
                ov_df=ov_df,
                clean_images=clean_images,
                ov_images=ov_images,
                force=force,
            )
            if fold == 0 and float(res["clean_val_wf1_tta8"]) < 0.78:
                raise RuntimeError(
                    f"Fold 0 Clean Val WF1 collapsed to {res['clean_val_wf1_tta8']:.4f} (< 0.78) on {backbone_key}."
                )

            if test_images is None:
                sample_df = pd.read_csv(DEFAULT_TEST_CSV)
                test_images = preload_images(sample_df["id"].astype(str).tolist(), DEFAULT_TEST_DIR)

            infer_fold_test_tta8_dual(
                experiment_dir=exp_dir,
                ckpt_dir=ckpt_dir,
                experiment_name=exp_name,
                backbone_key=backbone_key,
                test_images=test_images,
                fold=fold,
                batch_size=infer_batch_size,
                force=force,
            )
            if delete_ckpt:
                (ckpt_dir / f"{exp_name}__fold{fold}.pt").unlink(missing_ok=True)
    else:
        print(f"[local] {backbone_key}: requested folds {folds} already complete.", flush=True)

    if stitch_if_complete and all(fold_done_locally(backbone_key, f, out_root=out_root) for f in range(5)):
        return stitch_backbone_local(backbone_key, out_root=out_root)
    return None


def _load_fullres_models(out_root: Path) -> list[dict]:
    req = (
        "oof_metrics.json",
        "oof_clean_probs.npy",
        "oof_clean_logits.npy",
        "oof_overexposed_probs.npy",
        "oof_overexposed_restored_probs.npy",
        "test_probs.npy",
        "test_logits.npy",
        "test_probs_condrestore.npy",
        "test_logits_condrestore.npy",
    )
    loaded: list[dict] = []
    for oof_path in sorted(out_root.glob("*/oof_metrics.json")):
        edir = oof_path.parent
        if not all((edir / f).exists() for f in req):
            continue
        metrics = json.loads(oof_path.read_text(encoding="utf-8"))
        loaded.append(
            {
                "name": edir.name,
                "metrics": metrics,
                "oof_clean_probs": np.load(edir / "oof_clean_probs.npy"),
                "oof_clean_logits": np.load(edir / "oof_clean_logits.npy"),
                "oof_ov_probs": np.load(edir / "oof_overexposed_probs.npy"),
                "oof_ov_rest_probs": np.load(edir / "oof_overexposed_restored_probs.npy"),
                "test_probs": np.load(edir / "test_probs.npy"),
                "test_logits": np.load(edir / "test_logits.npy"),
                "test_probs_condrestore": np.load(edir / "test_probs_condrestore.npy"),
                "test_logits_condrestore": np.load(edir / "test_logits_condrestore.npy"),
            }
        )
    loaded.sort(key=lambda x: -float(x["metrics"]["clean_oof_weighted_f1"]))
    return loaded


def _load_prev_clean_models(prev_root: Path) -> list[dict]:
    loaded: list[dict] = []
    for name in PREV_CLEAN_MODELS:
        edir = prev_root / name
        req = (
            "oof_metrics.json",
            "oof_clean_probs.npy",
            "oof_clean_logits.npy",
            "oof_overexposed_probs.npy",
            "test_probs.npy",
            "test_logits.npy",
        )
        if not all((edir / f).exists() for f in req):
            continue
        metrics = json.loads((edir / "oof_metrics.json").read_text(encoding="utf-8"))
        loaded.append(
            {
                "name": name,
                "metrics": metrics,
                "oof_clean_probs": np.load(edir / "oof_clean_probs.npy"),
                "oof_clean_logits": np.load(edir / "oof_clean_logits.npy"),
                "oof_ov_probs": np.load(edir / "oof_overexposed_probs.npy"),
                "test_probs": np.load(edir / "test_probs.npy"),
                "test_logits": np.load(edir / "test_logits.npy"),
            }
        )
    return loaded


def ensemble_local(
    out_root: Path = FULLRES_OUT_ROOT,
    prev_clean_root: Path = PREV_CLEAN_OUT_ROOT,
    sub_root: Path = SUB_ROOT,
    clean_folds_csv: Path = DEFAULT_CLEAN_FOLDS,
    ov_folds_csv: Path = DEFAULT_OVEREXPOSED_FOLDS,
    test_csv: Path = DEFAULT_TEST_CSV,
) -> dict:
    """Optimize full-res hedged ensemble, export raw & condrestore submissions, and test super-ensemble."""
    clean_df, ov_df = ensure_splits(clean_folds_path=clean_folds_csv, overexposed_folds_path=ov_folds_csv)
    y_clean = clean_df["label"].to_numpy(dtype=np.int64)
    folds = clean_df["fold"].to_numpy(dtype=np.int64)
    y_ov = ov_df["true_label"].to_numpy(dtype=np.int64)
    sample_df = pd.read_csv(test_csv)

    models = _load_fullres_models(out_root)
    if not models:
        raise FileNotFoundError(f"No completed full-res hedged models found under {out_root}")

    names = [m["name"] for m in models]
    blend_info = optimize_ensemble_with_nested_cv(
        model_names=names,
        oof_probs_list=[m["oof_clean_probs"] for m in models],
        oof_logits_list=[m["oof_clean_logits"] for m in models],
        y_clean=y_clean,
        folds=folds,
    )
    w_arr = blend_info["weights_array"]
    mode = blend_info["mode"]

    oof_clean = _blend_predictions(
        [m["oof_clean_probs"] if mode == "prob" else m["oof_clean_logits"] for m in models],
        w_arr,
        mode=mode,
    )
    oof_ov_raw = _blend_predictions([m["oof_ov_probs"] for m in models], w_arr, mode="prob")
    oof_ov_rest = _blend_predictions([m["oof_ov_rest_probs"] for m in models], w_arr, mode="prob")

    clean_m = compute_classification_metrics(y_clean, oof_clean.argmax(axis=1), num_classes=NUM_CLASSES)
    ov_raw_wf1 = fast_weighted_f1(y_ov, oof_ov_raw.argmax(axis=1))
    ov_rest_wf1 = fast_weighted_f1(y_ov, oof_ov_rest.argmax(axis=1))

    mult_res = fit_class_multipliers_nested_cv(oof_clean, y_clean, folds)
    m_arr = np.asarray(mult_res["applied_multipliers"], dtype=np.float64)

    raw_test = _blend_predictions(
        [m["test_probs"] if mode == "prob" else m["test_logits"] for m in models],
        w_arr,
        mode=mode,
    )
    raw_test = (raw_test * m_arr)
    raw_test = (raw_test / np.maximum(raw_test.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)

    cr_test = _blend_predictions(
        [m["test_probs_condrestore"] if mode == "prob" else m["test_logits_condrestore"] for m in models],
        w_arr,
        mode=mode,
    )
    cr_test = (cr_test * m_arr)
    cr_test = (cr_test / np.maximum(cr_test.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)

    sub_raw_path = sub_root / "sub_291126_fullres_hedged_raw.csv"
    sub_cr_path = sub_root / "sub_291126_fullres_hedged_condrestore.csv"
    save_npy_atomic(raw_test, sub_root / "probs_sub_291126_fullres_hedged_raw.npy")
    save_npy_atomic(cr_test, sub_root / "probs_sub_291126_fullres_hedged_condrestore.npy")
    write_and_verify_submission(sample_df, raw_test, sub_raw_path, clean_folds_csv=clean_folds_csv)
    write_and_verify_submission(sample_df, cr_test, sub_cr_path, clean_folds_csv=clean_folds_csv)

    raw_vs_cr_agree = float((raw_test.argmax(axis=1) == cr_test.argmax(axis=1)).mean())
    n_test_flipped = int((raw_test.argmax(axis=1) != cr_test.argmax(axis=1)).sum())

    # Optional Super-Ensemble combining 291126 full-res hedged + 281126 clean models
    super_report = None
    prev_models = _load_prev_clean_models(prev_clean_root)
    if prev_models:
        all_models = [*models, *prev_models]
        all_names = [m["name"] for m in all_models]
        super_blend = optimize_ensemble_with_nested_cv(
            model_names=all_names,
            oof_probs_list=[m["oof_clean_probs"] for m in all_models],
            oof_logits_list=[m["oof_clean_logits"] for m in all_models],
            y_clean=y_clean,
            folds=folds,
        )
        super_gain_nested = float(super_blend["nested_cv_wf1"]) - float(blend_info["nested_cv_wf1"])
        super_exported = super_gain_nested > 0.0002
        super_info = {
            "chosen": super_blend["chosen"],
            "mode": super_blend["mode"],
            "weights": super_blend["weights"],
            "nested_cv_wf1": super_blend["nested_cv_wf1"],
            "full_oof_wf1": super_blend["full_oof_wf1"],
            "delta_nested_vs_fullres": round(super_gain_nested, 6),
            "exported": super_exported,
        }
        if super_exported:
            sw = super_blend["weights_array"]
            smode = super_blend["mode"]
            s_oof_clean = _blend_predictions(
                [m["oof_clean_probs"] if smode == "prob" else m["oof_clean_logits"] for m in all_models],
                sw,
                mode=smode,
            )
            s_oof_ov = _blend_predictions([m["oof_ov_probs"] for m in all_models], sw, mode="prob")
            s_mult = fit_class_multipliers_nested_cv(s_oof_clean, y_clean, folds)
            s_m_arr = np.asarray(s_mult["applied_multipliers"], dtype=np.float64)
            s_test = _blend_predictions(
                [m["test_probs"] if smode == "prob" else m["test_logits"] for m in all_models],
                sw,
                mode=smode,
            )
            s_test = (s_test * s_m_arr)
            s_test = (s_test / np.maximum(s_test.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)

            sub_super_path = sub_root / "sub_291126_super_ensemble.csv"
            save_npy_atomic(s_test, sub_root / "probs_sub_291126_super_ensemble.npy")
            write_and_verify_submission(sample_df, s_test, sub_super_path, clean_folds_csv=clean_folds_csv)
            super_info["overexposed_oof_wf1"] = round(fast_weighted_f1(y_ov, s_oof_ov.argmax(axis=1)), 6)
            super_info["multipliers"] = s_mult
            super_info["submission_csv"] = str(sub_super_path)
        super_report = super_info

    report = {
        "models": [
            {
                "name": m["name"],
                "clean_oof_wf1": float(m["metrics"]["clean_oof_weighted_f1"]),
                "clean_oof_mf1": float(m["metrics"]["clean_oof_macro_f1"]),
                "clean_oof_acc": float(m["metrics"]["clean_oof_accuracy"]),
                "overexposed_raw_oof_wf1": float(m["metrics"]["overexposed_oof_weighted_f1"]),
                "overexposed_restored_oof_wf1": float(m["metrics"]["overexposed_restored_oof_weighted_f1"]),
            }
            for m in models
        ],
        "blend": {k: v for k, v in blend_info.items() if k != "weights_array"},
        "ensemble_oof": {
            "weighted_f1": clean_m["weighted_f1"],
            "macro_f1": clean_m["macro_f1"],
            "accuracy": clean_m["accuracy"],
            "per_class_f1": clean_m["per_class_f1"],
            "confusion_matrix": clean_m["confusion_matrix"],
            "overexposed_raw_oof_wf1": round(ov_raw_wf1, 6),
            "overexposed_restored_oof_wf1": round(ov_rest_wf1, 6),
        },
        "multipliers": mult_res,
        "raw_vs_condrestore_test_agreement": round(raw_vs_cr_agree, 5),
        "raw_vs_condrestore_test_flips": n_test_flipped,
        "submission_raw_csv": str(sub_raw_path),
        "submission_condrestore_csv": str(sub_cr_path),
        "super_ensemble": super_report,
    }
    write_json_atomic(report, out_root / "ensemble_report.json")

    w_map = report["blend"]["weights"]
    md = [
        "# Colab Full-Resolution Hedged Ensemble Report (`291126`)",
        "",
        "## Completed 5-Fold Full-Res Hedged Models (8x TTA)",
        "",
        "| Model | Clean OOF WF1 | Clean Macro F1 | Clean Acc | Raw OV WF1 | Restored OV WF1 | Blend Weight |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in report["models"]:
        md.append(
            f"| `{row['name']}` | **{row['clean_oof_wf1']:.4f}** | {row['clean_oof_mf1']:.4f} | "
            f"{row['clean_oof_acc']:.4f} | {row['overexposed_raw_oof_wf1']:.4f} | "
            f"{row['overexposed_restored_oof_wf1']:.4f} | {w_map[row['name']]:.4f} |"
        )
    md.extend(
        [
            "",
            f"## Full-Res Hedged Ensemble (`{blend_info['chosen']}`)",
            "",
            f"- **Clean OOF WF1**: **{clean_m['weighted_f1']:.4f}** (nested-CV `{blend_info['nested_cv_wf1']:.4f}`, Macro F1 `{clean_m['macro_f1']:.4f}`, Acc `{clean_m['accuracy']:.4f}`)",
            f"- **Overexposed OOF WF1 (Raw)**: `{ov_raw_wf1:.4f}` | **Overexposed OOF WF1 (Restored)**: **`{ov_rest_wf1:.4f}`**",
            f"- **Multipliers**: raw `{mult_res['raw_oof_wf1']:.4f}` | Powell nested `{mult_res['best_powell']['nested_cv_wf1']:.4f}` | Nelder-Mead nested `{mult_res['best_nelder_mead']['nested_cv_wf1']:.4f}` | applied=`{mult_res['use_multipliers']}`",
            f"- **Raw submission**: `{sub_raw_path}`",
            f"- **Cond-Restored submission**: `{sub_cr_path}` (flipped `{n_test_flipped}` test frames, agreement `{raw_vs_cr_agree:.4f}`)",
        ]
    )
    if super_report is not None:
        md.extend(
            [
                "",
                "## Super-Ensemble Check (`291126 Full-Res Hedged` + `281126 Clean`)",
                "",
                f"- **Nested-CV WF1**: `{super_report['nested_cv_wf1']:.4f}` (Δ `{super_report['delta_nested_vs_fullres']:+.4f}` vs full-res hedged)",
                f"- **Full OOF WF1**: `{super_report['full_oof_wf1']:.4f}` | Exported=`{super_report['exported']}`",
            ]
        )
    write_text_atomic("\n".join(md) + "\n", out_root / "ensemble_report.md")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for VM-side full-resolution hedged tasks and local ensembling."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-models", action="store_true")
    parser.add_argument("--train-fold", action="store_true")
    parser.add_argument("--infer-fold", action="store_true")
    parser.add_argument("--stitch-local", action="store_true")
    parser.add_argument("--run-local-backbone", action="store_true")
    parser.add_argument("--stitch-and-infer", action="store_true")
    parser.add_argument("--ensemble-local", action="store_true")
    parser.add_argument("--backbone", choices=FULLRES_BACKBONE_ORDER, default=None)
    parser.add_argument("--backbones", nargs="+", choices=FULLRES_BACKBONE_ORDER, default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--infer-batch-size", type=int, default=128)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    if args.cache_models:
        cache_fullres_models(tuple(args.backbones) if args.backbones else FULLRES_BACKBONE_ORDER)
        return
    if args.train_fold:
        if not args.backbone:
            raise SystemExit("--train-fold requires --backbone")
        train_fullres_hedged_fold(
            backbone_key=args.backbone,
            fold=args.fold,
            num_workers=args.num_workers,
            force=args.force,
        )
        return
    if args.infer_fold:
        if not args.backbone:
            raise SystemExit("--infer-fold requires --backbone")
        infer_and_pack_fold(
            backbone_key=args.backbone,
            fold=args.fold,
            infer_batch_size=args.infer_batch_size,
            force=args.force,
        )
        return
    if args.stitch_local:
        if not args.backbone:
            raise SystemExit("--stitch-local requires --backbone")
        stitch_backbone_local(backbone_key=args.backbone)
        return
    if args.run_local_backbone:
        if not args.backbone:
            raise SystemExit("--run-local-backbone requires --backbone")
        run_local_backbone(
            backbone_key=args.backbone,
            folds=tuple(args.folds),
            num_workers=args.num_workers,
            infer_batch_size=args.infer_batch_size,
            force=args.force,
        )
        return
    if args.stitch_and_infer:
        if not args.backbone:
            raise SystemExit("--stitch-and-infer requires --backbone")
        stitch_and_infer_backbone(
            backbone_key=args.backbone,
            infer_batch_size=args.infer_batch_size,
            force=args.force,
        )
        return
    if args.ensemble_local:
        ensemble_local()
        return
    raise SystemExit(
        "Specify one of --cache-models, --train-fold, --infer-fold, --stitch-local, "
        "--run-local-backbone, --stitch-and-infer, or --ensemble-local"
    )


if __name__ == "__main__":
    main()
