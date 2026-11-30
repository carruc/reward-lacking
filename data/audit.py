"""Per-image dataset audit features (read-only over ``artifacts/dataset``).

One pass over every train/test PNG produces scalar features (integrity, photometry,
sharpness, banding, colour), a 32x32 block-median chroma map, and the team's
border-ring star-field vector (``data.cleaning``) used for near-duplicate evidence.
Nothing here uses labels, folds, or thresholds; detection lives in ``data.artifacts``.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from data.cleaning import _border_ring_mask, _extract_image_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
# Overridable for cloud runs (e.g. a read-only Kaggle input directory); outputs go to REWARD_ARTIFACTS_DIR.
DATASET_DIR = Path(os.environ.get("REWARD_DATA_DIR", REPO_ROOT / "artifacts" / "dataset"))
ARTIFACTS_DIR = Path(os.environ.get("REWARD_ARTIFACTS_DIR", REPO_ROOT / "artifacts"))
AUDIT_DIR = ARTIFACTS_DIR / "audit"

SKY_MARGIN = 16  # same outer-border width as SkyLevelPreprocess / ContrastRestorePreprocess
BLOCK = 8  # 256 / 8 = 32x32 chroma grid
BAND_OFFSET = 3  # compare each row/col with rows/cols +-3 away (catches stripes up to ~5 px)
_RING = _border_ring_mask(64, 32)


def _border(a: np.ndarray, m: int = SKY_MARGIN) -> np.ndarray:
    """Pixels of the outer ``m``-px frame, shape (n, C)."""
    mask = np.ones(a.shape[:2], bool)
    mask[m:-m, m:-m] = False
    return a[mask]


def _mad(v: np.ndarray) -> float:
    return float(np.median(np.abs(v - np.median(v))))


def chroma(rgb: np.ndarray) -> np.ndarray:
    """Opponent chroma (R-G, (R+G)/2-B) of an (..., 3) array; 0 for grey."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.stack([r - g, (r + g) / 2 - b], -1)


def band_score(x: np.ndarray, axis: int) -> float:
    """Strongest stripe along ``axis`` (0=rows, 1=cols), in noise sigmas.

    For each line, take the median of (line - mean of lines +-k) over each half of the
    line. A stripe shifts at least half a line; galaxies and stars cover a minority of a
    half-line, so the median ignores them. Normalised by a robust per-channel sigma.
    """
    x = np.moveaxis(x, axis, 0)  # (L, W, C)
    k = BAND_OFFSET
    d = x[k:-k] - 0.5 * (x[: -2 * k] + x[2 * k :])
    sigma = 1.4826 * np.median(np.abs(d - np.median(d, axis=(0, 1))), axis=(0, 1)) + 1e-3
    half = d.shape[1] // 2
    line = np.maximum(np.abs(np.median(d[:, :half], axis=1)), np.abs(np.median(d[:, half:], axis=1)))
    return float((line / sigma).max())


def image_features(a: np.ndarray) -> tuple[dict, np.ndarray]:
    """Scalar features and the 32x32x2 block-median chroma map of an HxWx3 uint8 image."""
    x = a.astype(np.float32)
    g = x @ np.array([0.299, 0.587, 0.114], np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    sky = np.median(_border(x), 0)
    gb = _border(g[..., None])[:, 0]
    h, w = g.shape
    # block medians: a star covering < half a block does not move them
    blocks = np.median(x.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK, 3).transpose(0, 2, 1, 3, 4).reshape(h // BLOCK, w // BLOCK, -1, 3), axis=2)
    cmap = chroma(blocks)  # (32, 32, 2): absolute R-G and yellow-blue per block
    c = h // 2
    feats = dict(
        mean_r=x[..., 0].mean(), mean_g=x[..., 1].mean(), mean_b=x[..., 2].mean(),
        std_gray=g.std(), max_gray=g.max(),
        center_gray=g[c - 32 : c + 32, c - 32 : c + 32].mean(),
        sky_r=sky[0], sky_g=sky[1], sky_b=sky[2], sky_level=sky.mean(),
        sky_cast=float(np.linalg.norm(chroma(sky))),
        sky_noise=1.4826 * _mad(gb),
        sat_frac=(a >= 250).any(-1).mean(),
        log_lap_var=np.log10(lap.var() + 1e-6),
        # sharpness independent of content: white sky noise gives MAD(lap)/MAD(pixel) = sqrt(20) ~ 4.47;
        # blur correlates neighbouring noise and lowers it. Border sky only (inside 1-px lap crop).
        sky_lap_ratio=_mad(_border(lap[..., None], SKY_MARGIN - 1)[:, 0]) / (_mad(gb) + 1e-6),
        row_band=band_score(x, 0), col_band=band_score(x, 1),
        rg_block_max=np.abs(cmap[..., 0]).max(),
    )
    return {k: float(v) for k, v in feats.items()}, cmap.astype(np.float16)


def _one(args: tuple[str, str, Path]) -> tuple[dict, np.ndarray, np.ndarray]:
    split, iid, root = args
    path = root / split / f"{iid}.png"
    with Image.open(path) as im:
        mode, (w, h) = im.mode, im.size
        a = np.asarray(im.convert("RGB"))
    feats, cmap = image_features(a)
    _, _, _, ring = _extract_image_stats(path, _RING)  # team's star-field vector
    meta = dict(split=split, id=iid, mode=mode, width=w, height=h, md5=hashlib.md5(a.tobytes()).hexdigest())
    return meta | feats, cmap, ring.astype(np.float16)


def save_aligned(path: Path, ids, arr: np.ndarray) -> None:
    """Save an array cache together with the image ids of its rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.asarray(ids, dtype=str), data=arr)


def load_aligned(path: Path, ids) -> np.ndarray:
    """Load an array cache, refusing it unless its row ids equal ``ids`` in order."""
    with np.load(path) as z:
        cached = z["ids"]
        ids = np.asarray(ids, dtype=str)
        if cached.shape != ids.shape or not (cached == ids).all():
            raise ValueError(f"{path.name}: cached row ids do not match the requested ids; rerun with force=True.")
        return z["data"]


def compute_features(root: Path = DATASET_DIR, out_dir: Path = AUDIT_DIR, force: bool = False) -> dict:
    """Compute (or load cached) features for all train+test images.

    Returns ``{"features": DataFrame, "chroma": (N,32,32,2), "ring": (N,3072)}``, rows aligned.
    """
    paths = {k: out_dir / f for k, f in [("features", "features.csv"), ("chroma", "block_chroma.npz"), ("ring", "ring.npz")]}
    if not force and all(p.exists() for p in paths.values()):
        df = pd.read_csv(paths["features"], keep_default_na=False)
        df["label"] = pd.to_numeric(df["label"]).astype("Int64")
        return dict(features=df, chroma=load_aligned(paths["chroma"], df["id"]), ring=load_aligned(paths["ring"], df["id"]))
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "sample_submission.csv")
    jobs = [("train", i, root) for i in train["id"]] + [("test", i, root) for i in test["id"]]
    with ProcessPoolExecutor() as ex:
        rows, cmaps, rings = zip(*ex.map(_one, jobs, chunksize=64), strict=True)
    df = pd.DataFrame(rows).merge(train, on="id", how="left")
    df["label"] = df["label"].astype("Int64")
    out = dict(features=df, chroma=np.stack(cmaps), ring=np.stack(rings))
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths["features"], index=False)
    save_aligned(paths["chroma"], df["id"], out["chroma"])
    save_aligned(paths["ring"], df["id"], out["ring"])
    return out
