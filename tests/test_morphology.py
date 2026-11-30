"""Synthetic-shape checks for data.morphology: invariances, expected orderings, numerical stability."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from data.morphology import FEATURES, features, image_morphology, preprocess

H = 256


def galaxy(q=1.0, angle=0.0, n=1.0, re=20.0, amp=150.0, bar=0.0, blob=0.0, noise=0.0, sky=30.0, seed=0):
    """Sersic profile (half-light radius re) with axis ratio q, optional bar (m=2), off-centre blob (m=1), sky noise."""
    yy, xx = np.mgrid[:H, :H].astype(float) - (H - 1) / 2
    c, s = np.cos(angle), np.sin(angle)
    u, v = c * xx + s * yy, -s * xx + c * yy
    r = np.hypot(u, v / q)
    bn = 2 * n - 1 / 3
    img = amp * np.exp(-bn * ((r / re) ** (1 / n) - 1))
    if bar:
        img += bar * np.exp(-((u / (1.2 * re)) ** 2 + (v / (0.2 * re)) ** 2))
    if blob:
        img += blob * np.exp(-(((u - 1.5 * re) ** 2 + v**2) / (0.6 * re) ** 2))
    img = img + sky
    if noise:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    return img


def feats(g):
    img, sigma = preprocess(g)
    return features(img, sigma)


def vec(d):
    return np.array([d[k] for k in FEATURES])


@pytest.mark.parametrize("transform", [lambda g: np.rot90(g, 1), lambda g: np.rot90(g, 2), lambda g: g[:, ::-1], lambda g: g.T])
def test_exact_dihedral_invariance(transform):
    g = galaxy(q=0.5, angle=0.4, bar=60, blob=40, noise=5)
    a, b = vec(feats(g)), vec(feats(np.ascontiguousarray(transform(g))))
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("deg", [17.0, 30.0, 45.0, 73.0])
def test_arbitrary_rotation_invariance(deg):
    g = galaxy(q=0.45, angle=0.2, bar=50)
    rot = ndi.rotate(g, deg, reshape=False, order=3, mode="nearest")
    a, b = feats(g), feats(rot)
    for k in FEATURES:
        if k == "centroid_offset":
            continue
        tol = 0.05 * max(abs(a[k]), 1.0) if k.startswith(("r", "elong", "sb_")) else 0.03
        assert abs(a[k] - b[k]) <= tol, (k, a[k], b[k])


def test_ellipticity_and_elongation():
    round_, flat = feats(galaxy(q=1.0)), feats(galaxy(q=0.5, angle=1.0))
    assert round_["ellipticity"] < 0.02 and abs(flat["ellipticity"] - 0.5) < 0.05
    assert abs(flat["elongation"] - 2.0) < 0.2


def test_concentration_gini_order():
    # equal total flux and noise: exponential disk (I_e=40) vs de Vaucouleurs (I_e~21) at the same r_e
    disk, bulge = feats(galaxy(n=1.0, re=15, amp=40, noise=5)), feats(galaxy(n=4.0, re=15, amp=21, noise=5))
    assert abs(disk["concentration"] - 2.7) < 0.2  # textbook C for an exponential profile
    assert bulge["concentration"] > disk["concentration"] + 1.0
    assert bulge["gini"] > disk["gini"] and bulge["m20"] < disk["m20"]


def test_asymmetry_noise_corrected_and_sensitive():
    sym = feats(galaxy(noise=6, seed=1))
    lop = feats(galaxy(blob=300, noise=6, seed=1))
    assert abs(sym["asymmetry"]) < 0.03
    assert lop["asymmetry"] > sym["asymmetry"] + 0.1
    assert lop["fourier_m1_b2"] > sym["fourier_m1_b2"] + 0.05


def test_bar_raises_m2_fourier_and_radial_alignment_drops():
    plain, barred = feats(galaxy(re=25)), feats(galaxy(re=25, bar=400))
    assert max(barred[f"fourier_m2_b{b}"] for b in range(3)) > max(plain[f"fourier_m2_b{b}"] for b in range(3)) + 0.1
    assert plain["grad_radial"] > 0.99 and barred["grad_radial"] < plain["grad_radial"] - 0.2


def test_intensity_scale_invariance_with_background_subtraction():
    g = galaxy(q=0.6, bar=40, noise=5)
    a, b = vec(feats(g)), vec(feats(30 + 2.5 * (g - 30)))
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("img", [np.full((H, H, 3), 30, np.uint8), np.zeros((H, H, 3), np.uint8),
                                 np.random.default_rng(0).integers(0, 255, (H, H, 3)).astype(np.uint8)])
@pytest.mark.parametrize("normalize", ["none", "peak", "asinh"])
def test_degenerate_images_are_finite(img, normalize):
    out = image_morphology(img, normalize=normalize)
    assert np.isfinite(vec(out)).all()
