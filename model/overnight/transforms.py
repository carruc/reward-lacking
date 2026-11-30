"""Contrast-restoration preprocessing, geometric/photometric transforms, and weighted dataset."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

from data.dataset import IMAGENET_MEAN, IMAGENET_STD, _outer_border_mask


class _Clamp01:
    """Picklable [0, 1] clamp transform after bicubic resizing."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(0.0, 1.0)


class ContrastRestorePreprocess:
    """Sky-anchored contrast restoration (``gamma`` or ``arcsinh``) for overexposed frames."""

    def __init__(
        self,
        mode: str = "gamma",
        target_sky: float = 33.0 / 255.0,
        sky_thresh: float = 42.0 / 255.0,
        margin: int = 16,
    ) -> None:
        if mode not in ("gamma", "arcsinh"):
            raise ValueError(f"Unknown restore mode '{mode}'. Expected 'gamma' or 'arcsinh'.")
        self.mode = mode
        self.target_sky = float(target_sky)
        self.sky_thresh = float(sky_thresh)
        self.margin = int(margin)
        self._border_mask_256 = _outer_border_mask(256, 256, self.margin)
        self._asinh_denom = math.asinh(1.5)

    def _get_mask(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        if height == 256 and width == 256:
            return self._border_mask_256.to(device)
        return _outer_border_mask(height, width, self.margin).to(device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            c, h, w = x.shape
            mask = self._get_mask(h, w, x.device)
            sky = x[:, mask].median(dim=1).values
            if float(sky.mean().item()) <= self.sky_thresh:
                return x
            sky_safe = sky.clamp(min=0.05, max=0.85).view(c, 1, 1)
            x_gain = (x * (self.target_sky / sky_safe)).clamp(0.0, 1.0)
            if self.mode == "gamma":
                return x_gain.clamp(1e-6, 1.0).pow(1.05).clamp(0.0, 1.0)
            return (torch.asinh(1.5 * x_gain) / self._asinh_denom).clamp(0.0, 1.0)

        if x.ndim == 4:
            b, c, h, w = x.shape
            mask = self._get_mask(h, w, x.device)
            sky = x[:, :, mask].median(dim=2).values  # (B, C)
            active = sky.mean(dim=1) > self.sky_thresh
            if not active.any():
                return x
            out = x.clone()
            sky_safe = sky[active].clamp(min=0.05, max=0.85).view(-1, c, 1, 1)
            x_gain = (out[active] * (self.target_sky / sky_safe)).clamp(0.0, 1.0)
            if self.mode == "gamma":
                out[active] = x_gain.clamp(1e-6, 1.0).pow(1.05).clamp(0.0, 1.0)
            else:
                out[active] = (torch.asinh(1.5 * x_gain) / self._asinh_denom).clamp(0.0, 1.0)
            return out

        raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(x.shape)}.")


class PhotometricHedgeTransform:
    """Low-probability exposure/gamma, Gaussian+Poisson noise, blur, and color hedging."""

    def __init__(
        self,
        p_exposure: float = 0.20,
        gain_range: tuple[float, float] = (0.80, 1.45),
        gamma_range: tuple[float, float] = (0.75, 1.30),
        p_noise: float = 0.20,
        p_blur: float = 0.15,
        blur_sigma: tuple[float, float] = (0.3, 1.4),
        p_color: float = 0.15,
        color_params: tuple[float, float, float, float] = (0.15, 0.15, 0.20, 0.12),
    ) -> None:
        self.p_exposure = float(p_exposure)
        self.gain_range = (float(gain_range[0]), float(gain_range[1]))
        self.gamma_range = (float(gamma_range[0]), float(gamma_range[1]))
        self.p_noise = float(p_noise)
        self.p_blur = float(p_blur)
        self.p_color = float(p_color)
        self.blur_op = v2.GaussianBlur(kernel_size=5, sigma=blur_sigma)
        b, c, s, h = color_params
        self.color_op = v2.ColorJitter(brightness=b, contrast=c, saturation=s, hue=h)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand((), device=x.device).item() < self.p_exposure:
            gain = float(torch.empty((), device=x.device).uniform_(*self.gain_range).item())
            gamma = float(torch.empty((), device=x.device).uniform_(*self.gamma_range).item())
            x = (x * gain).clamp(0.0, 1.0).clamp(1e-6, 1.0).pow(gamma).clamp(0.0, 1.0)

        if torch.rand((), device=x.device).item() < self.p_noise:
            peak = float(torch.empty((), device=x.device).uniform_(60.0, 180.0).item())
            sigma = float(torch.empty((), device=x.device).uniform_(0.005, 0.022).item())
            lam = x.clamp(0.0, 1.0) * peak
            x = torch.poisson(lam) / peak
            x = (x + torch.randn_like(x) * sigma).clamp(0.0, 1.0)

        if torch.rand((), device=x.device).item() < self.p_blur:
            x = self.blur_op(x).clamp(0.0, 1.0)

        if torch.rand((), device=x.device).item() < self.p_color:
            x = self.color_op(x).clamp(0.0, 1.0)

        return x


def _build_photometric_hedge(photo_profile: str = "mild") -> PhotometricHedgeTransform:
    if photo_profile == "mild":
        return PhotometricHedgeTransform()
    if photo_profile == "test_calibrated":
        return PhotometricHedgeTransform(
            p_exposure=0.25,
            gain_range=(0.65, 1.45),
            gamma_range=(0.72, 1.32),
            p_noise=0.20,
            p_blur=0.25,
            blur_sigma=(0.3, 1.8),
            p_color=0.25,
            color_params=(0.18, 0.18, 0.22, 0.20),
        )
    raise ValueError(f"Unknown photo_profile '{photo_profile}'. Expected 'mild' or 'test_calibrated'.")


def _geom_augment_ops() -> list[Callable]:
    """Full 360-degree rotation (reflect pad), H/V flips, and ±10% shift/scale jitter."""
    return [
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        v2.Pad(padding=112, padding_mode="reflect"),
        v2.RandomAffine(
            degrees=180,
            translate=(0.10, 0.10),
            scale=(0.90, 1.10),
            interpolation=v2.InterpolationMode.BILINEAR,
        ),
        v2.CenterCrop(256),
    ]


def build_train_transform(
    img_size: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    restore_mode: str | None = None,
    photo_profile: str = "mild",
) -> v2.Compose:
    """Build geometric + photometric-hedged training transform."""
    ops: list[Callable] = [v2.ToDtype(torch.float32, scale=True)]
    if restore_mode is not None:
        ops.append(ContrastRestorePreprocess(mode=restore_mode))
    ops.extend(_geom_augment_ops())
    ops.append(_build_photometric_hedge(photo_profile))
    if img_size != 256:
        ops.extend(
            [
                v2.Resize((img_size, img_size), interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
                _Clamp01(),
            ]
        )
    ops.append(v2.Normalize(mean=mean, std=std))
    return v2.Compose(ops)


def build_eval_transform(
    img_size: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    restore_mode: str | None = None,
) -> v2.Compose:
    """Build deterministic evaluation transform."""
    ops: list[Callable] = [v2.ToDtype(torch.float32, scale=True)]
    if restore_mode is not None:
        ops.append(ContrastRestorePreprocess(mode=restore_mode))
    if img_size != 256:
        ops.extend(
            [
                v2.Resize((img_size, img_size), interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
                _Clamp01(),
            ]
        )
    ops.append(v2.Normalize(mean=mean, std=std))
    return v2.Compose(ops)


class WeightedGalaxyDataset(Dataset):
    """Dataset returning ``(image, label, sample_weight)`` with separate clean vs overexposed pipelines."""

    def __init__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        indices: np.ndarray,
        sample_weights: np.ndarray | None = None,
        is_overexposed: np.ndarray | None = None,
        clean_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        ov_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.images = images
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        n_total = len(images)
        if sample_weights is None:
            self.sample_weights = np.ones(n_total, dtype=np.float32)
        else:
            self.sample_weights = np.asarray(sample_weights, dtype=np.float32)
        if is_overexposed is None:
            self.is_overexposed = np.zeros(n_total, dtype=bool)
        else:
            self.is_overexposed = np.asarray(is_overexposed, dtype=bool)
        self.clean_transform = clean_transform
        self.ov_transform = ov_transform if ov_transform is not None else clean_transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int, float]:
        src_idx = int(self.indices[item])
        img = self.images[src_idx]
        is_ov = bool(self.is_overexposed[src_idx])
        tfm = self.ov_transform if is_ov else self.clean_transform
        if tfm is not None:
            img = tfm(img)
        return img, int(self.labels[src_idx].item()), float(self.sample_weights[src_idx])


class IndexedWeightedDataset(Dataset):
    """Dataset returning ``(src_idx, image, label, sample_weight)`` for teacher-logit aligned KD."""

    def __init__(self, base_dataset: WeightedGalaxyDataset) -> None:
        self.base = base_dataset

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, item: int) -> tuple[int, torch.Tensor, int, float]:
        src_idx = int(self.base.indices[item])
        img, label, weight = self.base[item]
        return src_idx, img, label, weight
