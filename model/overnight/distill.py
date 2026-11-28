"""Stretch Step 13: Cross-architecture Knowledge Distillation and High-Confidence Pseudo-Labeling."""

from __future__ import annotations

import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.transforms import v2

from data.cleaning import DEFAULT_CLEAN_FOLDS
from model.overnight import CKPT_ROOT, NUM_CLASSES, OUT_ROOT, SUB_ROOT, write_json_atomic
from model.overnight.backbones import build_backbone, get_backbone_spec
from model.overnight.ensemble import optimize_ensemble_with_nested_cv, run_ensembling_and_submissions, select_clean_ensemble_models
from model.overnight.splits import DEFAULT_OVEREXPOSED_FOLDS, ensure_splits
from model.overnight.trainer import OvernightTrainConfig, stitch_5fold_oof, train_overnight_fold
from model.overnight.tta import infer_model_test_tta8, save_npy_atomic


def _tta4_views(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return (
        x,
        torch.rot90(x, k=1, dims=[-2, -1]),
        torch.flip(x, dims=[-1]),
        torch.flip(x, dims=[-2]),
    )


@torch.inference_mode()
def _predict_logits_tta4(
    model: torch.nn.Module,
    images_uint8: torch.Tensor,
    indices: np.ndarray,
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    batch_size: int = 128,
    channels_last: bool = False,
    device: torch.device | None = None,
) -> np.ndarray:
    if device is None:
        device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    model.eval()

    out = np.empty((len(indices), NUM_CLASSES), dtype=np.float32)
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    for start in range(0, len(indices), batch_size):
        end = min(start + batch_size, len(indices))
        idx_t = torch.as_tensor(indices[start:end], dtype=torch.long)
        xb = images_uint8[idx_t].to(device, non_blocking=True).float().div_(255.0)
        if xb.shape[-2] != img_size or xb.shape[-1] != img_size:
            xb = v2.functional.resize(
                xb,
                [img_size, img_size],
                interpolation=v2.InterpolationMode.BICUBIC,
                antialias=True,
            ).clamp_(0.0, 1.0)
        xb = (xb - mean_t) / std_t

        logits_sum = torch.zeros((end - start, NUM_CLASSES), dtype=torch.float32, device=device)
        for view in _tta4_views(xb):
            if channels_last:
                view = view.contiguous(memory_format=torch.channels_last)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits_sum += model(view).float()
        out[start:end] = (logits_sum / 4.0).cpu().numpy()
    return out


def compute_fold_teacher_logits(
    teacher_names: list[str],
    teacher_weights: dict[str, float],
    fold: int,
    clean_df: pd.DataFrame,
    clean_images: torch.Tensor,
    cache_dir: Path,
    out_root: Path = OUT_ROOT,
    ckpt_root: Path = CKPT_ROOT,
) -> np.ndarray:
    """Compute leak-free fold-k teacher logits on fold-k training images via fold-k checkpoints."""
    cache_path = cache_dir / f"teacher_train_logits_fold{fold}.npy"
    if cache_path.exists():
        return np.load(cache_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_idx = np.where(clean_df["fold"].to_numpy(dtype=np.int64) != fold)[0]
    full_logits = np.zeros((len(clean_df), NUM_CLASSES), dtype=np.float64)
    w_sum = 0.0

    for t_name in teacher_names:
        w = float(teacher_weights.get(t_name, 1.0 / len(teacher_names)))
        if w <= 1e-4:
            continue
        oof_meta = json.loads((out_root / t_name / "oof_metrics.json").read_text(encoding="utf-8"))
        bkey = oof_meta["backbone_key"]
        spec = get_backbone_spec(bkey)
        ckpt_path = ckpt_root / t_name / f"{t_name}__fold{fold}.pt"

        model, mean, std = build_backbone(bkey, pretrained=False, grad_checkpointing=False)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        model = model.to(device)
        if spec.channels_last:
            model = model.to(memory_format=torch.channels_last)

        t_logits = _predict_logits_tta4(
            model=model,
            images_uint8=clean_images,
            indices=train_idx,
            img_size=spec.img_size,
            mean=mean,
            std=std,
            batch_size=128,
            channels_last=spec.channels_last,
            device=device,
        )
        full_logits[train_idx] += w * t_logits.astype(np.float64)
        w_sum += w

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if w_sum > 0.0:
        full_logits[train_idx] /= w_sum
    out_f32 = full_logits.astype(np.float32)
    save_npy_atomic(out_f32, cache_path)
    return out_f32


def select_fold_pseudo_labels(
    teacher_names: list[str],
    teacher_weights: dict[str, float],
    fold: int,
    clean_df: pd.DataFrame,
    out_root: Path = OUT_ROOT,
    conf_thresh: float = 0.92,
    cap_mult: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select balanced high-confidence test pseudo-labels from fold-k teacher test probabilities."""
    blended = None
    w_sum = 0.0
    for t_name in teacher_names:
        w = float(teacher_weights.get(t_name, 1.0 / len(teacher_names)))
        if w <= 1e-4:
            continue
        p = np.load(out_root / t_name / f"fold{fold}_test_probs.npy").astype(np.float64)
        blended = w * p if blended is None else (blended + w * p)
        w_sum += w
    if blended is None or w_sum <= 0.0:
        raise RuntimeError("No teacher fold test probs found for pseudo-labeling.")
    blended /= w_sum

    conf = blended.max(axis=1)
    pred_cls = blended.argmax(axis=1)

    train_labels = clean_df[clean_df["fold"] != fold]["label"].to_numpy(dtype=np.int64)
    selected_indices: list[np.ndarray] = []
    for c in range(NUM_CLASSES):
        c_count = int((train_labels == c).sum())
        cap = max(1, int(round(cap_mult * c_count)))
        cand = np.where((pred_cls == c) & (conf >= conf_thresh))[0]
        if len(cand) > cap:
            order = np.argsort(-conf[cand])[:cap]
            cand = cand[order]
        selected_indices.append(cand)

    sel_idx = np.sort(np.concatenate(selected_indices))
    sel_labels = pred_cls[sel_idx].astype(np.int64)
    sel_weights = np.full(len(sel_idx), 0.5, dtype=np.float32)
    return sel_idx, sel_labels, sel_weights


def _choose_student_backbone(ensemble_report: dict, out_root: Path = OUT_ROOT) -> str:
    """Pick the stronger/faster non-ViT student (convnext_large or swin_large) from Phase 3 results."""
    scores: dict[str, float] = {}
    for row in ensemble_report["clean_models"]:
        exp_dir = out_root / row["name"]
        meta = json.loads((exp_dir / "oof_metrics.json").read_text(encoding="utf-8"))
        bkey = meta["backbone_key"]
        if bkey in ("convnext_large", "swin_large"):
            scores[bkey] = max(scores.get(bkey, -1.0), float(row["clean_oof_wf1"]))
    if not scores:
        return "convnext_large"
    return max(scores, key=scores.__getitem__)


def run_stretch_distill_and_pseudo(
    clean_df: pd.DataFrame,
    ov_df: pd.DataFrame,
    clean_images: torch.Tensor,
    ov_images: torch.Tensor,
    test_images: torch.Tensor,
    base_ensemble_report: dict,
    out_root: Path = OUT_ROOT,
    ckpt_root: Path = CKPT_ROOT,
    sub_root: Path = SUB_ROOT,
    test_csv: Path | None = None,
    start_time_sec: float | None = None,
    budget_hours: float = 16.0,
) -> dict:
    """Run Step 13a (KD) and Step 13b (pseudo-labeling) if budget remains, updating subs only on nested-CV gain."""
    from model.predict import DEFAULT_TEST_CSV

    if test_csv is None:
        test_csv = DEFAULT_TEST_CSV

    base_clean_models = [row["name"] for row in base_ensemble_report["clean_models"]]
    teacher_weights = base_ensemble_report["blend"]["weights"]
    student_backbone = _choose_student_backbone(base_ensemble_report, out_root=out_root)
    kd_exp = f"{student_backbone}__kd_T3__clean"
    pseudo_exp = f"{student_backbone}__pseudo92__clean"

    def _within_budget() -> bool:
        if start_time_sec is None:
            return True
        return ((time.perf_counter() - start_time_sec) / 3600.0) < budget_hours

    results: dict = {"student_backbone": student_backbone, "kd_exp": kd_exp, "pseudo_exp": pseudo_exp}

    # 13a: Cross-Architecture Knowledge Distillation (T=3.0)
    if _within_budget():
        print(f"\n=== Stretch 13a: Knowledge Distillation ({kd_exp}) ===", flush=True)
        kd_dir = out_root / kd_exp
        kd_dir.mkdir(parents=True, exist_ok=True)
        for fold in range(5):
            if not _within_budget():
                break
            t_logits = compute_fold_teacher_logits(
                teacher_names=base_clean_models,
                teacher_weights=teacher_weights,
                fold=fold,
                clean_df=clean_df,
                clean_images=clean_images,
                cache_dir=kd_dir / "teacher_cache",
                out_root=out_root,
                ckpt_root=ckpt_root,
            )
            cfg = OvernightTrainConfig(
                experiment_name=kd_exp,
                backbone_key=student_backbone,
                fold=fold,
                loss_type="kd",
                kd_temperature=3.0,
                kd_alpha=0.5,
                out_root=out_root,
                ckpt_root=ckpt_root,
            )
            train_overnight_fold(
                cfg=cfg,
                clean_df=clean_df,
                ov_df=ov_df,
                clean_images=clean_images,
                ov_images=ov_images,
                teacher_logits_clean=t_logits,
            )

        if all((kd_dir / f"fold{k}" / "metrics.json").exists() for k in range(5)):
            kd_oof = stitch_5fold_oof(kd_dir, clean_df=clean_df, ov_df=ov_df)
            infer_model_test_tta8(
                experiment_dir=kd_dir,
                ckpt_dir=ckpt_root / kd_exp,
                experiment_name=kd_exp,
                backbone_key=student_backbone,
                test_images=test_images,
            )
            results["kd_oof"] = {
                "clean_oof_wf1": kd_oof["clean_oof_weighted_f1"],
                "overexposed_oof_wf1": kd_oof["overexposed_oof_weighted_f1"],
            }

    # 13b: High-Confidence Pseudo-Labeling on public/full test set
    if _within_budget():
        print(f"\n=== Stretch 13b: High-Confidence Pseudo-Labeling ({pseudo_exp}) ===", flush=True)
        p_dir = out_root / pseudo_exp
        p_dir.mkdir(parents=True, exist_ok=True)
        for fold in range(5):
            if not _within_budget():
                break
            sel_idx, sel_labels, sel_weights = select_fold_pseudo_labels(
                teacher_names=base_clean_models,
                teacher_weights=teacher_weights,
                fold=fold,
                clean_df=clean_df,
                out_root=out_root,
                conf_thresh=0.92,
                cap_mult=1.5,
            )
            print(f"  [Pseudo fold {fold}] selected {len(sel_idx)}/{len(test_images)} test images (conf>=0.92)", flush=True)
            cfg = OvernightTrainConfig(
                experiment_name=pseudo_exp,
                backbone_key=student_backbone,
                fold=fold,
                loss_type="ce",
                out_root=out_root,
                ckpt_root=ckpt_root,
            )
            train_overnight_fold(
                cfg=cfg,
                clean_df=clean_df,
                ov_df=ov_df,
                clean_images=clean_images,
                ov_images=ov_images,
                extra_images=test_images[torch.as_tensor(sel_idx, dtype=torch.long)],
                extra_labels=sel_labels,
                extra_weights=sel_weights,
            )

        if all((p_dir / f"fold{k}" / "metrics.json").exists() for k in range(5)):
            p_oof = stitch_5fold_oof(p_dir, clean_df=clean_df, ov_df=ov_df)
            infer_model_test_tta8(
                experiment_dir=p_dir,
                ckpt_dir=ckpt_root / pseudo_exp,
                experiment_name=pseudo_exp,
                backbone_key=student_backbone,
                test_images=test_images,
            )
            results["pseudo_oof"] = {
                "clean_oof_wf1": p_oof["clean_oof_weighted_f1"],
                "overexposed_oof_wf1": p_oof["overexposed_oof_weighted_f1"],
            }

    # Check if adding completed stretch models strictly improves nested-CV Clean OOF WF1
    y_clean = clean_df["label"].to_numpy(dtype=np.int64)
    folds = clean_df["fold"].to_numpy(dtype=np.int64)
    base_nested_wf1 = float(base_ensemble_report["blend"]["nested_cv_wf1"])

    candidate_names = list(base_clean_models)
    for cname in (kd_exp, pseudo_exp):
        cdir = out_root / cname
        if (cdir / "oof_clean_probs.npy").exists() and (cdir / "test_probs.npy").exists():
            candidate_names.append(cname)

    updated = False
    if len(candidate_names) > len(base_clean_models):
        all_clean = select_clean_ensemble_models(out_root, explicit_models=candidate_names)
        probs_list = [np.load(out_root / m / "oof_clean_probs.npy") for m in all_clean]
        logits_list = [np.load(out_root / m / "oof_clean_logits.npy") for m in all_clean]
        cand_blend = optimize_ensemble_with_nested_cv(all_clean, probs_list, logits_list, y_clean, folds)
        results["candidate_nested_cv_wf1"] = cand_blend["nested_cv_wf1"]
        results["base_nested_cv_wf1"] = base_nested_wf1

        if float(cand_blend["nested_cv_wf1"]) > base_nested_wf1 + 1e-4:
            for fname in ("sub_281126_clean_ensemble.csv", "sub_281126_hedged_ensemble.csv"):
                src = sub_root / fname
                if src.exists():
                    shutil.copy2(src, sub_root / f"{src.stem}_pre_stretch.csv")
            for p_name in ("probs_sub_281126_clean_ensemble.npy", "probs_sub_281126_hedged_ensemble.npy"):
                src_p = sub_root / p_name
                if src_p.exists():
                    shutil.copy2(src_p, sub_root / f"{src_p.stem}_pre_stretch.npy")

            hedged_name = (
                base_ensemble_report["hedged_ensemble"]["hedged_model"]
                if base_ensemble_report.get("hedged_ensemble")
                else None
            )
            run_ensembling_and_submissions(
                out_root=out_root,
                sub_root=sub_root,
                clean_folds_csv=DEFAULT_CLEAN_FOLDS,
                ov_folds_csv=DEFAULT_OVEREXPOSED_FOLDS,
                test_csv=test_csv,
                clean_model_names=all_clean,
                hedged_model_name=hedged_name,
            )
            updated = True

    results["submissions_updated"] = updated
    write_json_atomic(results, out_root / "stretch_report.json")
    return results
