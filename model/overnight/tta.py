"""8x dihedral ($D_4$) Test-Time Augmentation inference for OOF and test sets."""

from __future__ import annotations

import gc
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.transforms import v2

from model.overnight import NUM_CLASSES
from model.overnight.backbones import build_backbone, get_backbone_spec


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
    """Run GPU-batched 8x dihedral TTA and return ``(mean_probs_f32, mean_logits_f32)``."""
    if device is None:
        device = next(model.parameters()).device
    use_amp = device.type == "cuda"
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
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(view).float()
            logits_sum += logits
            probs_sum += torch.softmax(logits, dim=1)

        probs_out[start:end] = (probs_sum / 8.0).cpu().numpy()
        logits_out[start:end] = (logits_sum / 8.0).cpu().numpy()

    return probs_out, logits_out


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
