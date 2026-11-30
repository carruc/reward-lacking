"""Synthetic checks for data.audit / data.artifacts / model.device (no dataset needed)."""

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.ndimage import gaussian_filter

from data.artifacts import alien_margin, is_dev, match_overexposed, otsu, robust_z
from data.audit import band_score, image_features, load_aligned, save_aligned
from model.device import select_device

RNG = np.random.default_rng(0)


def sky(mean=35.0, sigma=8.0):
    return np.clip(mean + RNG.normal(0, sigma, (256, 256, 3)), 0, 255).astype(np.float32)


def test_otsu_splits_bimodal_sample():
    lo, hi = RNG.normal(33, 2, 3000), RNG.normal(75, 6, 1000)
    t = otsu(np.r_[lo, hi])
    assert (lo < t).mean() > 0.99 and (hi > t).mean() > 0.99


def test_robust_z():
    ref = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert robust_z(np.array([3.0]), ref)[0] == 0
    assert robust_z(np.array([30.0]), ref)[0] > 10


def test_band_score_catches_half_line_stripe_not_galaxy():
    x = sky()
    yy, xx = np.mgrid[:256, :256]
    galaxy = x + 200 * np.exp(-(((yy - 128) / 6) ** 2 + ((xx - 128) / 50) ** 2))[..., None]  # edge-on blob
    assert band_score(galaxy, 0) < 2
    striped = x.copy()
    striped[100:102, :140, 0] += 40  # red stripe over half a row
    assert band_score(striped, 0) > 3  # +40 on sigma_d = 8*sqrt(1.5) ~ 4 sigma; clean images ~0.5
    assert band_score(striped, 1) < 2


def test_features_blank_sharpness_and_offaxis_colour():
    blank, _ = image_features(np.full((256, 256, 3), 30, np.uint8))
    assert blank["std_gray"] < 5

    noisy = sky()
    sharp, _ = image_features(noisy.astype(np.uint8))
    blurred, _ = image_features(np.clip(gaussian_filter(noisy, (1.2, 1.2, 0)), 0, 255).astype(np.uint8))
    assert 4.0 < sharp["sky_lap_ratio"] < 5.0  # white noise -> sqrt(20)
    assert blurred["sky_lap_ratio"] < 0.6 * sharp["sky_lap_ratio"]

    green = noisy.copy()
    green[150:230, 20:120, 1] += 120  # green wash patch
    _, cmap = image_features(np.clip(green, 0, 255).astype(np.uint8))
    rg = np.abs(cmap[..., 0].astype(np.float32))
    assert rg[20:28, 4:14].min() > 80 and np.median(rg) < 10


def test_match_overexposed_verifies_only_real_duplicates():
    n_dark, d = 300, 3072
    ring = RNG.normal(size=(n_dark + 20, d)).astype(np.float32)
    ring[n_dark:n_dark + 10] = ring[:10] + 0.2 * RNG.normal(size=(10, d))  # bright copies of dark 0..9
    n = len(ring)
    bright = np.r_[np.zeros(n_dark, bool), np.ones(20, bool)]
    df = pd.DataFrame({"split": "train", "id": [f"i{k}" for k in range(n)], "label": 0})
    flags = pd.DataFrame({"overexposed_flag": bright, "blank_flag": False})
    m, thr = match_overexposed(df, ring, flags)
    assert m["verified"].tolist() == [True] * 10 + [False] * 10
    assert (m["matched_id"].iloc[:10] == [f"i{k}" for k in range(10)]).all()
    assert thr < 0.5


def test_alien_margin_is_leave_one_out_nearest_neighbour():
    centers = np.eye(4, 16, dtype=np.float32)
    emb = np.repeat(centers[:2], 20, 0) + 0.05 * RNG.normal(size=(40, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    alien = np.r_[np.ones(20, bool), np.zeros(20, bool)]
    ref = np.zeros(40, bool)
    ref[::2] = True
    m = alien_margin(emb, ref, alien)
    assert ((m > 0) == alien).all()  # LOO: exemplars still classified correctly


def test_is_dev_deterministic_fraction():
    ids = pd.Series([f"train_{k:05d}" for k in range(4000)])
    a, b = is_dev(ids), is_dev(ids)
    assert (a == b).all() and 0.27 < a.mean() < 0.33


def test_select_device(monkeypatch):
    assert select_device().type in {"cuda", "mps", "cpu"}
    monkeypatch.setenv("REWARD_DEVICE", "cpu")
    assert select_device().type == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            select_device("cuda")


def test_aligned_cache_refuses_reordered_ids(tmp_path):
    path = tmp_path / "c.npz"
    save_aligned(path, ["a", "b", "c"], np.arange(3))
    assert load_aligned(path, ["a", "b", "c"]).tolist() == [0, 1, 2]
    with pytest.raises(ValueError):
        load_aligned(path, ["b", "a", "c"])
    with pytest.raises(ValueError):
        load_aligned(path, ["a", "b"])
