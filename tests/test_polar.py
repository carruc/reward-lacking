"""Synthetic checks for data.polar: pitch recovery, bars, invariances, blur, numerical stability."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from data.polar import FEATURES, polar_features

H = 256


def spiral(pitch_deg=20.0, m=2, arm=60.0, disk=80.0, bar=0.0, angle=0.0, noise=3.0, seed=0, sky=30.0):
    """Exponential disk + m-armed logarithmic spiral of the given pitch (+ optional bar), as HxWx3 float."""
    yy, xx = np.mgrid[:H, :H].astype(float) - (H - 1) / 2
    r = np.hypot(yy, xx) + 1e-6
    th = np.arctan2(yy, xx) - angle
    img = disk * np.exp(-r / 12)
    phase = m * (th - np.log(r / 8) / np.tan(np.radians(pitch_deg)))
    img += arm * (1 + np.cos(phase)) / 2 * np.exp(-0.5 * ((np.log(r) - np.log(30)) / 0.45) ** 2)
    if bar:
        u, v = np.cos(angle) * xx + np.sin(angle) * yy, -np.sin(angle) * xx + np.cos(angle) * yy
        img += bar * np.exp(-((u / 25) ** 2 + (v / 4) ** 2))
    img = img + sky + np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.repeat(np.clip(img, 0, 255)[..., None], 3, -1)


@pytest.mark.parametrize("pitch", [12.0, 20.0, 35.0])
def test_log_polar_recovers_pitch(pitch):
    f = polar_features(spiral(pitch), log=True)
    assert abs(f["spiral_m2_pitch"] - pitch) < 3.0 and f["spiral_m2_r2"] > 0.9


def test_tight_spiral_recovered_by_both_samplings():
    # Hypothesis "log-polar beats linear-polar on tight spirals" was NOT supported: with 64 radial samples over
    # 0.1-1.5 r80 and a fit from 0.2 r80, linear sampling is fine enough to unwrap the phase. Recorded as a negative result.
    img = spiral(10.0)
    assert abs(polar_features(img, log=True)["spiral_m2_pitch"] - 10.0) < 3.0
    assert abs(polar_features(img, log=False)["spiral_m2_pitch"] - 10.0) < 3.0


def test_bar_has_constant_phase_and_strong_inner_m2():
    barred = polar_features(spiral(20.0, arm=0.0, bar=150.0), log=True)
    plain = polar_features(spiral(20.0, arm=0.0), log=True)
    assert barred["spiral_m2_pitch"] > 70.0
    assert barred["pow_m2_b0"] > 10 * plain["pow_m2_b0"]


def test_ordering_tight_lt_loose():
    assert polar_features(spiral(12.0))["spiral_m2_pitch"] < polar_features(spiral(30.0))["spiral_m2_pitch"]


@pytest.mark.parametrize("tf", [lambda a: np.rot90(a), lambda a: a[:, ::-1], lambda a: a[::-1].transpose(1, 0, 2)])
def test_exact_dihedral_invariance(tf):
    a = spiral(18.0, angle=0.3)
    f, g = polar_features(a), polar_features(np.ascontiguousarray(tf(a)))
    np.testing.assert_allclose([f[k] for k in FEATURES], [g[k] for k in FEATURES], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("deg", [23.0, 45.0, 71.0])
def test_arbitrary_rotation_approximate_invariance(deg):
    a = spiral(18.0)
    b = ndi.rotate(a, deg, axes=(0, 1), reshape=False, order=3, mode="nearest")
    f, g = polar_features(a), polar_features(b)
    assert abs(f["spiral_m2_pitch"] - g["spiral_m2_pitch"]) < 2.0
    assert abs(f["pow_m2_b1"] - g["pow_m2_b1"]) <= 0.1 * f["pow_m2_b1"] + 1e-3


@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_blur_keeps_pitch(sigma):
    a = spiral(20.0)
    assert abs(polar_features(a, blur=sigma)["spiral_m2_pitch"] - polar_features(a)["spiral_m2_pitch"]) < 3.0


@pytest.mark.parametrize("img", [np.full((H, H, 3), 30.0), np.zeros((H, H, 3)), np.random.default_rng(0).uniform(0, 255, (H, H, 3))])
@pytest.mark.parametrize("log", [True, False])
def test_degenerate_images_are_finite(img, log):
    f = polar_features(img, log=log)
    assert np.isfinite([f[k] for k in FEATURES]).all()
