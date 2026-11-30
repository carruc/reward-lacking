"""Structural (morphology) features from competition images only.

Pipeline per image: greyscale -> optional blur -> background subtraction (16-px border sky median) ->
optional intensity normalisation -> segmentation (smoothed image > K_SEG * sky sigma, component nearest
the centre) -> features measured about the flux centroid. All features are invariant to rotation and
reflection of the input (orientation itself is reported separately and excluded from ``FEATURES``).

Features
- centroid offset, second moments -> ellipticity 1-b/a, elongation a/b
- radial profile: r20, r50, r80 (growth curve), concentration 5 log10(r80/r20), mean surface brightness
  in 8 log-spaced annuli (out to 2 r80) relative to the mean surface brightness inside r50
- rotational asymmetry A (180 deg about centroid, noise-corrected), smoothness S (clumpiness)
- Gini and M20 (Lotz et al. 2004 definitions)
- gradient orientation relative to the radial direction: radial alignment <cos 2phi>, unsigned spiral
  term |<sin 2phi>|, orientation entropy
- Fourier descriptors |F_m| / max(F_0, N_theta * sigma) (m = 1..4) of the azimuthal profile in three
  radial bands; the noise floor keeps faint outer bands from dividing by ~0

Nothing is fitted: no labels, folds or test statistics are used.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from data.audit import ARTIFACTS_DIR, DATASET_DIR, SKY_MARGIN

MORPH_DIR = ARTIFACTS_DIR / "morphology"
K_SEG = 2.0  # segmentation threshold in sky sigmas
SEG_SMOOTH = 1.5  # px Gaussian smoothing before thresholding
N_ANNULI = 8
N_THETA = 64
FOURIER_BANDS = ((0.2, 0.5), (0.5, 1.0), (1.0, 1.5))  # in units of r80
SIGMA_FLOOR = 0.5  # grey levels (uint8 quantisation ~0.29)
LUMA = np.array([0.299, 0.587, 0.114])

FEATURES = (
    ["centroid_offset", "ellipticity", "elongation", "r20", "r50", "r80", "concentration",
     "asymmetry", "smoothness", "gini", "m20", "grad_radial", "grad_spiral", "grad_entropy", "seg_area_frac"]
    + [f"sb_rel_{k}" for k in range(N_ANNULI)]
    + [f"fourier_m{m}_b{b}" for b in range(len(FOURIER_BANDS)) for m in range(1, 5)]
)


def to_gray(a: np.ndarray, mode: str = "luminance") -> np.ndarray:
    """HxWx3 -> HxW float. ``luminance`` | ``mean`` | ``r`` | ``g`` | ``b``."""
    a = a.astype(np.float64)
    if mode == "luminance":
        return a @ LUMA
    if mode == "mean":
        return a.mean(-1)
    return a[..., "rgb".index(mode)]


def _border(g: np.ndarray, m: int = SKY_MARGIN) -> np.ndarray:
    mask = np.ones(g.shape, bool)
    mask[m:-m, m:-m] = False
    return g[mask]


def preprocess(g: np.ndarray, background: bool = True, normalize: str = "none", blur: float = 0.0) -> tuple[np.ndarray, float]:
    """Return (image, sky sigma). ``normalize``: ``none`` | ``peak`` (divide by max) | ``asinh`` (nonlinear stretch)."""
    if blur > 0:
        g = ndi.gaussian_filter(g, blur)
    sky = _border(g)
    med = np.median(sky)
    sigma = max(1.4826 * np.median(np.abs(sky - med)), SIGMA_FLOOR)
    img = g - med if background else g.copy()
    if normalize == "peak":
        scale = max(img.max(), 1e-9)
        img, sigma = img / scale, sigma / scale
    elif normalize == "asinh":
        img, sigma = np.arcsinh(img / sigma), 1.0  # sky noise maps to ~1 after the stretch
    elif normalize != "none":
        raise ValueError(normalize)
    return img, sigma


def segment(img: np.ndarray, sigma: float, k: float = K_SEG) -> np.ndarray:
    """Component of (smoothed > k*sigma) nearest the image centre; central disk if nothing is detected."""
    h, w = img.shape
    lab, n = ndi.label(ndi.gaussian_filter(img, SEG_SMOOTH) > k * sigma)
    yy, xx = np.mgrid[:h, :w]
    ry = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2)  # distance to the pixel-grid centre
    if n:
        d = ndi.minimum(ry, lab, index=np.arange(1, n + 1))
        mask = lab == 1 + int(np.argmin(d))
        if mask.sum() >= 20:
            return ndi.binary_fill_holes(mask)
    return ry <= 8


def _rotate180(img: np.ndarray, cy: float, cx: float) -> np.ndarray:
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]].astype(np.float64)
    return ndi.map_coordinates(img, [2 * cy - yy, 2 * cx - xx], order=1, mode="nearest")


def gini(values: np.ndarray) -> float:
    """Gini coefficient of |values| (0 = uniform, 1 = all flux in one pixel)."""
    x = np.sort(np.abs(values))
    n = len(x)
    if n < 2 or x.sum() <= 0:
        return 0.0
    return float(np.sum((2 * np.arange(1, n + 1) - n - 1) * x) / (x.mean() * n * (n - 1)))


def m20(f: np.ndarray, r2: np.ndarray) -> float:
    """log10 of the second moment of the brightest 20 % of flux over the total second moment."""
    total = np.sum(f * r2)
    if total <= 0:
        return 0.0
    order = np.argsort(f)[::-1]
    cum = np.cumsum(f[order])
    top = order[: max(1, int(np.searchsorted(cum, 0.2 * cum[-1])) + 1)]
    return float(np.log10(max(np.sum(f[top] * r2[top]), 1e-12) / total))


def features(img: np.ndarray, sigma: float) -> dict:
    """All structural features of a preprocessed image (see module docstring)."""
    h, w = img.shape
    mask = segment(img, sigma)
    f = np.clip(img, 0, None) * mask
    flux = max(f.sum(), 1e-9)
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    cy, cx = (f * yy).sum() / flux, (f * xx).sum() / flux
    dy, dx = yy - cy, xx - cx
    myy, mxx, mxy = (f * dy**2).sum() / flux, (f * dx**2).sum() / flux, (f * dx * dy).sum() / flux
    tr, det = mxx + myy, mxx * myy - mxy**2
    disc = np.sqrt(max(tr**2 / 4 - det, 0.0))
    lam1, lam2 = tr / 2 + disc, max(tr / 2 - disc, 1e-9)
    a, b = np.sqrt(max(lam1, 1e-9)), np.sqrt(lam2)

    # growth curve over all positive flux within 1.5x the segment's extent
    r = np.hypot(dy, dx)
    rmax = max(1.5 * r[mask].max(), 4.0)
    sel = (r <= rmax) & (img > 0)
    order = np.argsort(r[sel])
    rs, cum = r[sel][order], np.cumsum(img[sel][order])
    tot = max(cum[-1] if len(cum) else 0.0, 1e-9)
    rq = {q: float(rs[min(np.searchsorted(cum, q * tot), len(rs) - 1)]) if len(rs) else 1.0 for q in (0.2, 0.5, 0.8)}
    r20, r50, r80 = max(rq[0.2], 0.5), max(rq[0.5], 0.5), max(rq[0.8], 0.5)

    edges = np.geomspace(1.0, max(2 * r80, 2.0), N_ANNULI + 1)
    edges[0] = 0.0  # first bin is the central disk, never empty
    sb = np.array([img[(r >= lo) & (r < hi)].mean() if ((r >= lo) & (r < hi)).any() else 0.0 for lo, hi in zip(edges[:-1], edges[1:])])
    sb_r50 = 0.5 * tot / (np.pi * r50**2)  # mean surface brightness inside r50 (> 0 by construction)
    sb_rel = sb / sb_r50

    # asymmetry and smoothness, noise-corrected with white-noise expectations
    n_pix = mask.sum()
    absflux = max(np.abs(img[mask]).sum(), 1e-9)
    asym = (np.abs(img - _rotate180(img, cy, cx))[mask].sum() - n_pix * 2 * sigma / np.sqrt(np.pi)) / (2 * absflux)
    resid = img - ndi.gaussian_filter(img, max(0.25 * r50, 0.5))
    smooth = (np.clip(resid[mask], 0, None).sum() - n_pix * sigma / np.sqrt(2 * np.pi)) / absflux

    # gradient orientation relative to the radial direction (rotation invariant)
    gy, gx = ndi.sobel(img, 0), ndi.sobel(img, 1)
    mag = np.hypot(gx, gy) * mask
    phi = np.arctan2(gy, gx) - np.arctan2(dy, dx)
    wsum = max(mag.sum(), 1e-9)
    hist = np.histogram(np.mod(phi, np.pi)[mask], bins=8, range=(0, np.pi), weights=mag[mask])[0]
    p = hist / max(hist.sum(), 1e-9)

    # Fourier magnitudes of azimuthal profiles (rotation -> phase only; reflection -> conjugate)
    theta = np.linspace(0, 2 * np.pi, N_THETA, endpoint=False)
    fourier = {}
    for bi, (lo, hi) in enumerate(FOURIER_BANDS):
        radii = np.linspace(lo * r80, hi * r80, 6)
        ring = ndi.map_coordinates(img, [cy + radii[:, None] * np.sin(theta), cx + radii[:, None] * np.cos(theta)], order=1, mode="nearest")
        spec = np.abs(np.fft.rfft(ring, axis=1))
        rel = spec[:, 1:5] / np.maximum(spec[:, :1], N_THETA * sigma)
        for m in range(1, 5):
            fourier[f"fourier_m{m}_b{bi}"] = float(np.clip(rel[:, m - 1], 0, 10).mean())

    out = dict(
        centroid_offset=float(np.hypot(cy - (h - 1) / 2, cx - (w - 1) / 2)), ellipticity=float(1 - b / a), elongation=float(a / b),
        orientation=float(0.5 * np.arctan2(2 * mxy, mxx - myy)),  # not rotation invariant; excluded from FEATURES
        r20=r20, r50=r50, r80=r80, concentration=float(5 * np.log10(r80 / r20)),
        asymmetry=float(asym), smoothness=float(smooth), gini=gini(img[mask]),
        m20=m20(f[mask], (dy**2 + dx**2)[mask]),
        grad_radial=float((mag * np.cos(2 * phi)).sum() / wsum), grad_spiral=float(abs((mag * np.sin(2 * phi)).sum()) / wsum),
        grad_entropy=float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(8)), seg_area_frac=float(n_pix / (h * w)),
    )
    out |= {f"sb_rel_{k}": float(v) for k, v in enumerate(sb_rel)} | fourier
    return out


def image_morphology(a: np.ndarray, gray: str = "luminance", background: bool = True, normalize: str = "none", blur: float = 0.0) -> dict:
    """Features of an HxWx3 uint8 image under one preprocessing configuration."""
    img, sigma = preprocess(to_gray(a, gray), background, normalize, blur)
    return features(img, sigma)


def _one(args: tuple) -> dict:
    split, iid, root, cfg = args
    with Image.open(root / split / f"{iid}.png") as im:
        a = np.asarray(im.convert("RGB"))
    return dict(split=split, id=iid) | image_morphology(a, **cfg)


def extract(ids: pd.DataFrame, root: Path = DATASET_DIR, **cfg) -> pd.DataFrame:
    """Features for rows of ``ids`` (columns ``split``, ``id``), in the same order."""
    jobs = [(s, i, root, cfg) for s, i in zip(ids["split"], ids["id"], strict=True)]
    with ProcessPoolExecutor() as ex:
        return pd.DataFrame(list(ex.map(_one, jobs, chunksize=32)))


def compute_all(root: Path = DATASET_DIR, out_dir: Path = MORPH_DIR, force: bool = False) -> pd.DataFrame:
    """Default-configuration features for every train+test image, cached with ids."""
    path = out_dir / "features.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    train, test = pd.read_csv(root / "train.csv"), pd.read_csv(root / "sample_submission.csv")
    ids = pd.concat([train.assign(split="train"), test.assign(split="test")])[["split", "id"]]
    df = extract(ids, root)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
