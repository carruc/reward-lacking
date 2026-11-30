"""Polar-coordinate galaxy representations and spiral descriptors (exploratory, competition images only).

The image (luminance, sky-subtracted, as in ``data.morphology``) is resampled on a polar grid centred on the flux centroid,
either linear in r or logarithmic in r. Along theta, the Fourier transform gives F_m(r) for each radius.

- Angular power: |F_m|^2 / max(F_0, N_theta*sigma)^2 averaged over radial bands (in units of r80). Rotation changes only
  phases, reflection conjugates them, so the power is invariant to both.
- Spiral phase: for a logarithmic spiral of pitch angle psi, arg F_m(r) = -m ln(r) / tan(psi) + const. A weighted linear fit
  of the unwrapped phase against ln r gives |slope| = m / tan(psi). Rotation adds a constant (slope unchanged); reflection
  flips the sign (|slope| unchanged). A bar has constant phase (pitch -> 90 deg), tight spirals small pitch, loose spirals larger.
  If too few radii carry an m-mode above the noise floor, the fit is reported as "no winding": slope 0, R^2 0, pitch 90.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from data.morphology import features as morph_features
from data.morphology import preprocess, segment, to_gray

N_R = 64
N_THETA = 128
BANDS = ((0.2, 0.5), (0.5, 1.0), (1.0, 1.5))  # units of r80
FIT_RANGE = (0.2, 1.2)  # units of r80 for the phase fit
MIN_REL_AMP = 0.05  # |F_m| / max(F_0, N_theta*sigma) required for a radius to enter the phase fit
MODES = (1, 2, 3, 4)
SPIRAL_MODES = (2, 3)


def frame(img: np.ndarray, sigma: float) -> dict:
    """Flux centroid (as in ``data.morphology``) and growth-curve radii."""
    mask = segment(img, sigma)
    f = np.clip(img, 0, None) * mask
    flux = max(f.sum(), 1e-9)
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    m = morph_features(img, sigma)
    return dict(cy=float((f * yy).sum() / flux), cx=float((f * xx).sum() / flux), r50=m["r50"], r80=m["r80"])


def to_polar(img: np.ndarray, cy: float, cx: float, r_min: float, r_max: float, log: bool,
             n_r: int = N_R, n_theta: int = N_THETA) -> tuple[np.ndarray, np.ndarray]:
    """(n_r, n_theta) polar resampling (bilinear). Returns (polar image, radii)."""
    radii = np.geomspace(r_min, r_max, n_r) if log else np.linspace(r_min, r_max, n_r)
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    coords = [cy + radii[:, None] * np.sin(theta), cx + radii[:, None] * np.cos(theta)]
    return ndi.map_coordinates(img, coords, order=1, mode="nearest"), radii


def angular_spectrum(polar: np.ndarray, m_max: int = max(MODES)) -> np.ndarray:
    """Complex F_m(r), m = 0..m_max, for every radius."""
    return np.fft.rfft(polar, axis=1)[:, : m_max + 1]


def spiral_fit(spec: np.ndarray, radii: np.ndarray, m: int, r_lo: float, r_hi: float, floor: np.ndarray) -> dict:
    """Weighted fit of unwrapped arg F_m against ln r over [r_lo, r_hi] where the mode is above the noise floor."""
    rel = np.abs(spec[:, m]) / floor
    sel = (radii >= r_lo) & (radii <= r_hi) & (rel >= MIN_REL_AMP)
    amp = float(rel[(radii >= r_lo) & (radii <= r_hi)].mean()) if ((radii >= r_lo) & (radii <= r_hi)).any() else 0.0
    if sel.sum() < 4:
        return dict(slope=0.0, r2=0.0, pitch=90.0, amp=amp)
    x = np.log(radii[sel])
    phi = np.unwrap(np.angle(spec[sel, m]))
    w = rel[sel] ** 2
    xm, pm = np.average(x, weights=w), np.average(phi, weights=w)
    sxx = np.average((x - xm) ** 2, weights=w)
    slope = float(np.average((x - xm) * (phi - pm), weights=w) / max(sxx, 1e-12))
    resid = phi - (pm + slope * (x - xm))
    var = np.average((phi - pm) ** 2, weights=w)
    r2 = float(1 - np.average(resid**2, weights=w) / var) if var > 1e-12 else 0.0
    return dict(slope=abs(slope), r2=max(r2, 0.0), pitch=float(np.degrees(np.arctan2(m, abs(slope)))), amp=amp)


def polar_features(a: np.ndarray, log: bool = True, blur: float = 0.0) -> dict:
    """Rotation/reflection-invariant polar features of an HxWx3 image (uint8 or float in [0, 255])."""
    img, sigma = preprocess(to_gray(a), blur=blur)
    fr = frame(img, sigma)
    r80 = max(fr["r80"], 2.0)
    polar, radii = to_polar(img, fr["cy"], fr["cx"], max(1.0, 0.1 * r80), 1.5 * r80, log)
    spec = angular_spectrum(polar)
    floor = np.maximum(np.abs(spec[:, 0]), N_THETA * sigma)
    out = {}
    for b, (lo, hi) in enumerate(BANDS):
        sel = (radii >= lo * r80) & (radii <= hi * r80)
        for m in MODES:
            out[f"pow_m{m}_b{b}"] = float(np.mean((np.abs(spec[sel, m]) / floor[sel]) ** 2)) if sel.any() else 0.0
    for m in SPIRAL_MODES:
        fit = spiral_fit(spec, radii, m, FIT_RANGE[0] * r80, FIT_RANGE[1] * r80, floor)
        out |= {f"spiral_m{m}_{k}": v for k, v in fit.items()}
    return out


FEATURES = [f"pow_m{m}_b{b}" for b in range(len(BANDS)) for m in MODES] + [
    f"spiral_m{m}_{k}" for m in SPIRAL_MODES for k in ("slope", "r2", "pitch", "amp")]


def _one(args: tuple) -> dict:
    from PIL import Image

    from model.probes import apply_view

    split, iid, root, log, view = args
    with Image.open(root / split / f"{iid}.png") as im:
        a = np.asarray(im.convert("RGB"))
    return dict(id=iid) | polar_features(apply_view(a, view), log=log)


def extract(rows, log: bool = True, view: str = "orig", root=None):
    """Polar features for rows (``split``, ``id``) under a ``model.probes`` view, in row order."""
    from concurrent.futures import ProcessPoolExecutor

    import pandas as pd

    from data.audit import DATASET_DIR

    root = DATASET_DIR if root is None else root
    jobs = [(s, i, root, log, view) for s, i in zip(rows["split"], rows["id"], strict=True)]
    with ProcessPoolExecutor() as ex:
        return pd.DataFrame(list(ex.map(_one, jobs, chunksize=32)))
