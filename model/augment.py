"""Corruption-robust augmentation on float HxWx3 arrays in [0, 255] (per sample, in data-loader workers).

All ranges are pre-specified, generic magnitudes. None is fitted to, or calibrated on, test images. Stripe and colour-patch
artifacts are included because those corruption types occur in the TRAINING set (Phase 01 audit: banding and local colour flags).

``augment`` returns the image and whether any photometric (feature-changing) operation fired, so callers can decide whether cached
rotation/reflection-invariant morphology features are still exact for this sample.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np
from scipy import ndimage as ndi


@dataclass(frozen=True)
class AugConfig:
    dihedral: bool = True            # random flip + 90-degree rotation (exact; structural features exactly invariant)
    p_rotate: float = 0.0            # arbitrary rotation, reflect padding (approximately invariant)
    p_affine: float = 0.0            # isotropic scale + translation
    scale: tuple[float, float] = (0.9, 1.1)
    translate: float = 0.06          # fraction of image size
    p_blur: float = 0.0
    blur_sigma: tuple[float, float] = (0.3, 2.0)
    p_exposure: float = 0.0
    gain: tuple[float, float] = (0.7, 1.4)
    gamma: tuple[float, float] = (0.8, 1.25)
    p_sky: float = 0.0               # additive sky-background offset (grey levels), shared + small per-channel part
    sky_shift: float = 12.0
    sky_channel: float = 3.0
    p_colour: float = 0.0            # per-channel gains, saturation and hue rotation
    channel_gain: tuple[float, float] = (0.9, 1.1)
    saturation: tuple[float, float] = (0.7, 1.3)
    hue_deg: float = 20.0
    p_contrast: float = 0.0
    contrast: tuple[float, float] = (0.75, 1.3)
    p_noise: float = 0.0
    noise_sigma: tuple[float, float] = (1.0, 6.0)
    p_stripe: float = 0.0            # thin coloured row/column stripes (train-observed artifact type)
    p_patch: float = 0.0             # soft coloured elliptical wash (train-observed artifact type)

    def to_dict(self) -> dict:
        return asdict(self)


PROFILES = {
    "none": AugConfig(dihedral=False),
    "geom": AugConfig(dihedral=True, p_rotate=0.5, p_affine=0.5),
    "robust": AugConfig(dihedral=True, p_rotate=0.5, p_affine=0.5, p_blur=0.3, p_exposure=0.3, p_sky=0.3, p_colour=0.3,
                        p_contrast=0.3, p_noise=0.2, p_stripe=0.05, p_patch=0.05),
}


def make_config(profile: str = "geom", **overrides) -> AugConfig:
    return replace(PROFILES[profile], **overrides)


# ---------------------------------------------------------------- operations
def _yiq_hue(x: np.ndarray, deg: float) -> np.ndarray:
    m = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return x @ (np.linalg.inv(m) @ rot @ m).T


def _sky(x: np.ndarray) -> np.ndarray:
    b = np.ones(x.shape[:2], bool)
    b[16:-16, 16:-16] = False
    return np.median(x[b], axis=0)


def augment(x: np.ndarray, cfg: AugConfig, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    """Return (augmented image in [0, 255], photometric_applied)."""
    x = x.astype(np.float32, copy=True)
    u = rng.random
    if cfg.dihedral:
        x = np.rot90(x, int(rng.integers(4)))
        if u() < 0.5:
            x = x[:, ::-1]
        x = np.ascontiguousarray(x)
    if u() < cfg.p_rotate:
        x = ndi.rotate(x, rng.uniform(0, 360), axes=(0, 1), reshape=False, order=1, mode="reflect")
    if u() < cfg.p_affine:
        s = rng.uniform(*cfg.scale)
        h, w = x.shape[:2]
        t = rng.uniform(-cfg.translate, cfg.translate, 2) * (h, w)
        c = np.array([(h - 1) / 2, (w - 1) / 2])
        mat = np.diag([1 / s, 1 / s, 1.0])
        offset = list(c - (c + t) / s) + [0.0]
        x = ndi.affine_transform(x, mat, offset=offset, order=1, mode="reflect")
    photometric = False
    if u() < cfg.p_blur:
        sig = rng.uniform(*cfg.blur_sigma)
        x = ndi.gaussian_filter(x, (sig, sig, 0))
        photometric = True
    if u() < cfg.p_exposure:
        x = 255.0 * np.clip(x * rng.uniform(*cfg.gain) / 255.0, 0, 1) ** rng.uniform(*cfg.gamma)
        photometric = True
    if u() < cfg.p_sky:
        x = x + rng.uniform(-cfg.sky_shift, cfg.sky_shift) + rng.uniform(-cfg.sky_channel, cfg.sky_channel, 3)
        photometric = True
    if u() < cfg.p_colour:
        x = x * rng.uniform(*cfg.channel_gain, 3)
        grey = x.mean(-1, keepdims=True)
        x = grey + (x - grey) * rng.uniform(*cfg.saturation)
        x = _yiq_hue(x, rng.uniform(-cfg.hue_deg, cfg.hue_deg))
        photometric = True
    if u() < cfg.p_contrast:
        m = x.mean((0, 1), keepdims=True)
        x = m + (x - m) * rng.uniform(*cfg.contrast)
        photometric = True
    if u() < cfg.p_noise:
        x = x + rng.normal(0, rng.uniform(*cfg.noise_sigma), x.shape)
        photometric = True
    if u() < cfg.p_stripe:
        h, w = x.shape[:2]
        for _ in range(int(rng.integers(1, 4))):
            width, col, a = int(rng.integers(1, 4)), rng.uniform(0, 255, 3), rng.uniform(0.4, 1.0)
            if u() < 0.5:
                r0, c0, c1 = int(rng.integers(0, h - width)), *sorted(rng.integers(0, w, 2))
                x[r0 : r0 + width, c0 : max(c1, c0 + w // 2)] = a * col + (1 - a) * x[r0 : r0 + width, c0 : max(c1, c0 + w // 2)]
            else:
                c0, r0, r1 = int(rng.integers(0, w - width)), *sorted(rng.integers(0, h, 2))
                x[r0 : max(r1, r0 + h // 2), c0 : c0 + width] = a * col + (1 - a) * x[r0 : max(r1, r0 + h // 2), c0 : c0 + width]
        photometric = True
    if u() < cfg.p_patch:
        h, w = x.shape[:2]
        yy, xx = np.mgrid[:h, :w]
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        ry, rx = rng.uniform(0.1, 0.4) * h, rng.uniform(0.1, 0.4) * w
        mask = 1 / (1 + np.exp(-6 * (1 - ((yy - cy) / ry) ** 2 - ((xx - cx) / rx) ** 2)))
        sky = _sky(x)
        x = x + (mask[..., None] * rng.uniform(0.3, 0.8)) * (rng.uniform(0, 255, 3) - sky)
        photometric = True
    return np.clip(x, 0, 255).astype(np.float32), photometric
