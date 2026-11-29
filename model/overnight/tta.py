"""8x dihedral ($D_4$) Test-Time Augmentation inference for OOF and test sets."""

from __future__ import annotations

import gc
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.transforms import v2

from data.dataset import _outer_border_mask
from model.overnight import NUM_CLASSES
from model.overnight.backbones import build_backbone, get_backbone_spec, select_amp_dtype
from model.overnight.transforms import ContrastRestorePreprocess


def dihedral_8_views(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return all 8 exact $D_4$ dihedral views (4 rotations x 2 flips) of ``(B, C, H, W)``."""
    xf = torch.flip(x, dims=[-1])
    return (
        x,
        torch.rot90(x, k=1, dims=[-2, -1]),
        torch.rot90(x, k=2, dims=[-2, -1]),
        torch.rot90(x, k=3, dims=[-2, -1]),
        xf,
        torch.rot90(xf, k=1, dims=[-2, -1]),
        torch.rot90(xf, k=2, dims=[-2, -1]),
        torch.rot90(xf, k=3, dims=[-2, -1]),
    )


def save_npy_atomic(arr: np.ndarray, path: Path) -> None:
    """Atomically write a NumPy array ensuring the temp path ends with ``.npy``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(path)


@torch.inference_mode()
def _predict_tensor_tta8_once(
    model: nn.Module,
    images_uint8: torch.Tensor,
    indices: np.ndarray | None,
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    batch_size: int,
    channels_last: bool,
    restore_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-attempt GPU-batched 8x dihedral TTA inference."""
    use_amp = device.type == "cuda"
    amp_dtype = select_amp_dtype(device)
    model.eval()

    idx_arr = np.arange(len(images_uint8), dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    n_samples = len(idx_arr)
    probs_out = np.empty((n_samples, NUM_CLASSES), dtype=np.float32)
    logits_out = np.empty((n_samples, NUM_CLASSES), dtype=np.float32)

    mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch_idx = torch.as_tensor(idx_arr[start:end], dtype=torch.long)
        xb = images_uint8[batch_idx].to(device, non_blocking=True).float().div_(255.0)
        if restore_fn is not None:
            xb = restore_fn(xb)
        if xb.shape[-2] != img_size or xb.shape[-1] != img_size:
            xb = v2.functional.resize(
                xb,
                [img_size, img_size],
                interpolation=v2.InterpolationMode.BICUBIC,
                antialias=True,
            ).clamp_(0.0, 1.0)
        xb = (xb - mean_t) / std_t

        probs_sum = torch.zeros((end - start, NUM_CLASSES), dtype=torch.float32, device=device)
        logits_sum = torch.zeros((end - start, NUM_CLASSES), dtype=torch.float32, device=device)
        for view in dihedral_8_views(xb):
            if channels_last:
                view = view.contiguous(memory_format=torch.channels_last)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(view).float()
            logits_sum += logits
            probs_sum += torch.softmax(logits, dim=1)

        probs_out[start:end] = (probs_sum / 8.0).cpu().numpy()
        logits_out[start:end] = (logits_sum / 8.0).cpu().numpy()
        if n_samples >= 2000 and (end % 4096 < batch_size or end == n_samples):
            print(f"    tta8 progress: {end}/{n_samples}", flush=True)

    return probs_out, logits_out


@torch.inference_mode()
def predict_tensor_tta8(
    model: nn.Module,
    images_uint8: torch.Tensor,
    indices: np.ndarray | None,
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    batch_size: int = 128,
    channels_last: bool = False,
    restore_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run GPU-batched 8x dihedral TTA with automatic batch halving on CUDA OOM."""
    if device is None:
        device = next(model.parameters()).device
    try:
        return _predict_tensor_tta8_once(
            model=model,
            images_uint8=images_uint8,
            indices=indices,
            img_size=img_size,
            mean=mean,
            std=std,
            batch_size=batch_size,
            channels_last=channels_last,
            restore_fn=restore_fn,
            device=device,
        )
    except torch.cuda.OutOfMemoryError:
        if device.type != "cuda" or batch_size <= 16:
            raise
        new_bs = max(16, batch_size // 2)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"    [TTA8] CUDA OOM at bs={batch_size}; retrying with bs={new_bs}", flush=True)
        return predict_tensor_tta8(
            model=model,
            images_uint8=images_uint8,
            indices=indices,
            img_size=img_size,
            mean=mean,
            std=std,
            batch_size=new_bs,
            channels_last=channels_last,
            restore_fn=restore_fn,
            device=device,
        )


def infer_model_test_tta8(
    experiment_dir: Path,
    ckpt_dir: Path,
    experiment_name: str,
    backbone_key: str,
    test_images: torch.Tensor,
    batch_size: int = 128,
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Run resumable 5-fold 8x TTA test inference and save per-fold and averaged probs/logits."""
    agg_probs_path = experiment_dir / "test_probs.npy"
    agg_logits_path = experiment_dir / "test_logits.npy"
    if agg_probs_path.exists() and agg_logits_path.exists() and not force:
        return np.load(agg_probs_path), np.load(agg_logits_path)

    spec = get_backbone_spec(backbone_key)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_test = len(test_images)
    probs_sum = np.zeros((n_test, NUM_CLASSES), dtype=np.float64)
    logits_sum = np.zeros((n_test, NUM_CLASSES), dtype=np.float64)

    for fold in folds:
        fold_probs_path = experiment_dir / f"fold{fold}_test_probs.npy"
        fold_logits_path = experiment_dir / f"fold{fold}_test_logits.npy"
        if fold_probs_path.exists() and fold_logits_path.exists() and not force:
            fold_probs = np.load(fold_probs_path)
            fold_logits = np.load(fold_logits_path)
            print(f"  [TTA8 test] {experiment_name} fold {fold}: loaded cached", flush=True)
        else:
            ckpt_path = ckpt_dir / f"{experiment_name}__fold{fold}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing checkpoint for TTA8 inference: {ckpt_path}")
            model, mean, std = build_backbone(backbone_key, pretrained=False, grad_checkpointing=False)
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model = model.to(device)
            if spec.channels_last:
                model = model.to(memory_format=torch.channels_last)
            fold_probs, fold_logits = predict_tensor_tta8(
                model=model,
                images_uint8=test_images,
                indices=None,
                img_size=spec.img_size,
                mean=mean,
                std=std,
                batch_size=batch_size,
                channels_last=spec.channels_last,
                restore_fn=None,
                device=device,
            )
            save_npy_atomic(fold_probs, fold_probs_path)
            save_npy_atomic(fold_logits, fold_logits_path)
            print(f"  [TTA8 test] {experiment_name} fold {fold}: inferred {n_test} samples", flush=True)
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        probs_sum += fold_probs.astype(np.float64)
        logits_sum += fold_logits.astype(np.float64)

    mean_probs = (probs_sum / float(len(folds))).astype(np.float32)
    mean_logits = (logits_sum / float(len(folds))).astype(np.float32)
    save_npy_atomic(mean_probs, agg_probs_path)
    save_npy_atomic(mean_logits, agg_logits_path)
    return mean_probs, mean_logits


def find_bright_indices(
    images_uint8: torch.Tensor,
    sky_thresh: float = 42.0 / 255.0,
    margin: int = 16,
    batch_size: int = 512,
) -> np.ndarray:
    """Return indices of images whose outer-border RGB sky median mean exceeds ``sky_thresh``."""
    n, _c, h, w = images_uint8.shape
    mask = _outer_border_mask(h, w, margin)
    thresh_u8 = float(sky_thresh) * 255.0
    bright: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = images_uint8[start:end][:, :, mask].float()
        sky_mean = xb.median(dim=2).values.mean(dim=1)
        hits = np.where(sky_mean.numpy() > thresh_u8)[0] + start
        if len(hits) > 0:
            bright.append(hits)
    return np.concatenate(bright).astype(np.int64) if bright else np.empty(0, dtype=np.int64)


def infer_fold_test_tta8_dual(
    experiment_dir: Path,
    ckpt_dir: Path,
    experiment_name: str,
    backbone_key: str,
    test_images: torch.Tensor,
    fold: int,
    batch_size: int = 128,
    sky_thresh: float = 42.0 / 255.0,
    bright_idx: np.ndarray | None = None,
    force: bool = False,
) -> dict[str, np.ndarray]:
    """Run raw and conditional sky-restored 8x TTA test inference for a single fold."""
    fp_path = experiment_dir / f"fold{fold}_test_probs.npy"
    fl_path = experiment_dir / f"fold{fold}_test_logits.npy"
    cr_fp_path = experiment_dir / f"fold{fold}_test_probs_condrestore.npy"
    cr_fl_path = experiment_dir / f"fold{fold}_test_logits_condrestore.npy"
    if (
        fp_path.exists()
        and fl_path.exists()
        and cr_fp_path.exists()
        and cr_fl_path.exists()
        and not force
    ):
        print(f"  [TTA8 dual] {experiment_name} fold {fold}: loaded cached", flush=True)
        return {
            "raw_probs": np.load(fp_path),
            "raw_logits": np.load(fl_path),
            "condrestore_probs": np.load(cr_fp_path),
            "condrestore_logits": np.load(cr_fl_path),
        }

    ckpt_path = ckpt_dir / f"{experiment_name}__fold{fold}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint for TTA8 dual inference: {ckpt_path}")

    spec = get_backbone_spec(backbone_key)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if bright_idx is None:
        bright_idx = find_bright_indices(test_images, sky_thresh=sky_thresh)
    restore_op = ContrastRestorePreprocess(mode="gamma", sky_thresh=sky_thresh)
    n_test = len(test_images)
    print(f"  [TTA8 dual] {experiment_name} fold {fold}: {len(bright_idx)}/{n_test} frames > sky_thresh", flush=True)

    model, mean, std = build_backbone(backbone_key, pretrained=False, grad_checkpointing=False)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to(device)
    if spec.channels_last:
        model = model.to(memory_format=torch.channels_last)

    if fp_path.exists() and fl_path.exists() and not force:
        fp = np.load(fp_path)
        fl = np.load(fl_path)
    else:
        fp, fl = predict_tensor_tta8(
            model=model,
            images_uint8=test_images,
            indices=None,
            img_size=spec.img_size,
            mean=mean,
            std=std,
            batch_size=batch_size,
            channels_last=spec.channels_last,
            restore_fn=None,
            device=device,
        )
        save_npy_atomic(fp, fp_path)
        save_npy_atomic(fl, fl_path)

    cr_fp = fp.copy()
    cr_fl = fl.copy()
    if len(bright_idx) > 0:
        bp, bl = predict_tensor_tta8(
            model=model,
            images_uint8=test_images,
            indices=bright_idx,
            img_size=spec.img_size,
            mean=mean,
            std=std,
            batch_size=batch_size,
            channels_last=spec.channels_last,
            restore_fn=restore_op,
            device=device,
        )
        cr_fp[bright_idx] = bp
        cr_fl[bright_idx] = bl
    save_npy_atomic(cr_fp, cr_fp_path)
    save_npy_atomic(cr_fl, cr_fl_path)
    print(f"  [TTA8 dual] {experiment_name} fold {fold}: inferred {n_test} raw + {len(bright_idx)} restored", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "raw_probs": fp,
        "raw_logits": fl,
        "condrestore_probs": cr_fp,
        "condrestore_logits": cr_fl,
    }


def average_fold_test_tta8_dual(
    experiment_dir: Path,
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict[str, np.ndarray]:
    """Average saved per-fold dual 8x TTA test arrays and write aggregate `.npy` files."""
    first_probs = np.load(experiment_dir / f"fold{folds[0]}_test_probs.npy")
    n_test = len(first_probs)
    raw_probs_sum = np.zeros((n_test, NUM_CLASSES), dtype=np.float64)
    raw_logits_sum = np.zeros((n_test, NUM_CLASSES), dtype=np.float64)
    cr_probs_sum = np.zeros((n_test, NUM_CLASSES), dtype=np.float64)
    cr_logits_sum = np.zeros((n_test, NUM_CLASSES), dtype=np.float64)

    for fold in folds:
        raw_probs_sum += np.load(experiment_dir / f"fold{fold}_test_probs.npy").astype(np.float64)
        raw_logits_sum += np.load(experiment_dir / f"fold{fold}_test_logits.npy").astype(np.float64)
        cr_probs_sum += np.load(experiment_dir / f"fold{fold}_test_probs_condrestore.npy").astype(np.float64)
        cr_logits_sum += np.load(experiment_dir / f"fold{fold}_test_logits_condrestore.npy").astype(np.float64)

    n_f = float(len(folds))
    raw_probs = (raw_probs_sum / n_f).astype(np.float32)
    raw_logits = (raw_logits_sum / n_f).astype(np.float32)
    cr_probs = (cr_probs_sum / n_f).astype(np.float32)
    cr_logits = (cr_logits_sum / n_f).astype(np.float32)

    save_npy_atomic(raw_probs, experiment_dir / "test_probs.npy")
    save_npy_atomic(raw_logits, experiment_dir / "test_logits.npy")
    save_npy_atomic(cr_probs, experiment_dir / "test_probs_condrestore.npy")
    save_npy_atomic(cr_logits, experiment_dir / "test_logits_condrestore.npy")
    return {
        "raw_probs": raw_probs,
        "raw_logits": raw_logits,
        "condrestore_probs": cr_probs,
        "condrestore_logits": cr_logits,
    }


def infer_model_test_tta8_dual(
    experiment_dir: Path,
    ckpt_dir: Path,
    experiment_name: str,
    backbone_key: str,
    test_images: torch.Tensor,
    batch_size: int = 128,
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    sky_thresh: float = 42.0 / 255.0,
    force: bool = False,
) -> dict[str, np.ndarray]:
    """Run 8x TTA test inference for both raw inputs and conditional sky-restored bright frames."""
    raw_p_path = experiment_dir / "test_probs.npy"
    raw_l_path = experiment_dir / "test_logits.npy"
    cr_p_path = experiment_dir / "test_probs_condrestore.npy"
    cr_l_path = experiment_dir / "test_logits_condrestore.npy"
    if (
        raw_p_path.exists()
        and raw_l_path.exists()
        and cr_p_path.exists()
        and cr_l_path.exists()
        and not force
    ):
        return {
            "raw_probs": np.load(raw_p_path),
            "raw_logits": np.load(raw_l_path),
            "condrestore_probs": np.load(cr_p_path),
            "condrestore_logits": np.load(cr_l_path),
        }

    bright_idx = find_bright_indices(test_images, sky_thresh=sky_thresh)
    for fold in folds:
        infer_fold_test_tta8_dual(
            experiment_dir=experiment_dir,
            ckpt_dir=ckpt_dir,
            experiment_name=experiment_name,
            backbone_key=backbone_key,
            test_images=test_images,
            fold=fold,
            batch_size=batch_size,
            sky_thresh=sky_thresh,
            bright_idx=bright_idx,
            force=force,
        )
    return average_fold_test_tta8_dual(experiment_dir=experiment_dir, folds=folds)
