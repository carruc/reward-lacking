"""Synthetic checks for model.probes (no dataset needed)."""

import numpy as np
import pandas as pd

from data.morphology import FEATURES
from eval.label_noise import group_folds
from model.probes import (
    FAMILIES, Spec, apply_view, build_matrix, error_recovery, paired_bootstrap, robust_columns, run_cv,
)

RNG = np.random.default_rng(0)


def synthetic(n_per=30, d_emb=24):
    y = np.repeat(np.arange(10), n_per)
    centers = RNG.normal(0, 2, (10, d_emb))
    emb = centers[y] + RNG.normal(0, 1, (len(y), d_emb))
    struct = RNG.normal(0, 1, (len(y), len(FEATURES)))
    struct[:, 0] += y  # one informative structural feature
    return y, {"convnext": emb, "struct": struct}


def test_families_partition_features():
    cols = [c for fam in FAMILIES.values() for c in fam]
    assert sorted(cols) == sorted(FEATURES) and len(cols) == len(set(cols)) == 35


def test_views():
    a = RNG.integers(0, 255, (256, 256, 3)).astype(np.uint8)
    assert np.array_equal(apply_view(a, "rot90"), np.rot90(a).astype(np.float32))
    for v in ("orig", "blur1", "blur2", "rot45"):
        out = apply_view(a, v)
        assert out.shape == a.shape and out.dtype == np.float32 and 0 <= out.min() and out.max() <= 255
    assert apply_view(a, "blur2").std() < apply_view(a, "blur1").std() < a.std()


def test_build_matrix_order():
    y, f = synthetic()
    x, n_emb = build_matrix(f, Spec("t", emb=("convnext",), struct="all"), list(FEATURES))
    assert n_emb == 24 and x.shape == (len(y), 24 + 35)
    assert np.array_equal(x[:, 24], f["struct"][:, 0])
    x, n_emb = build_matrix(f, Spec("t", struct=("gini", "m20")), ["gini", "m20"])
    assert n_emb == 0 and np.array_equal(x, f["struct"][:, [FEATURES.index("gini"), FEATURES.index("m20")]])


def test_robust_columns():
    orig = RNG.normal(size=(200, 35))
    copy = RNG.normal(size=(200, 35))
    copy[:, :5] = orig[:, :5] * 3 + 1  # monotone transform -> rho = 1
    assert robust_columns(copy, orig) == list(FEATURES[:5])


def test_run_cv_is_leakage_safe_and_scores_copies_with_the_right_fold():
    y, f = synthetic()
    groups = np.arange(len(y)) // 2
    folds = group_folds(y, groups, 4)
    orig_idx = RNG.choice(len(y), 40, replace=False)
    ov = {"feats": {k: v[orig_idx] for k, v in f.items()}, "fold": folds[orig_idx], "orig_idx": orig_idx}
    spec = Spec("fused", emb=("convnext",), struct="robust")
    a = run_cv(spec, {"orig": f}, y, groups, folds, ov=ov, n_jobs=1)
    # copies identical to their originals must get the same prediction as the originals' OOF prediction
    np.testing.assert_allclose(a["ov_proba"], a["proba"]["orig"][orig_idx], atol=1e-12)
    # changing the labels of fold-0 rows must not change fold-0 predictions (they are never fitted on)
    y2 = y.copy()
    y2[folds == 0] = (y2[folds == 0] + 3) % 10
    b = run_cv(spec, {"orig": f}, y2, groups, folds, ov=ov, n_jobs=1)
    np.testing.assert_allclose(a["proba"]["orig"][folds == 0], b["proba"]["orig"][folds == 0], atol=1e-12)
    assert all(info["struct_cols"] == list(FEATURES) for info in a["folds"])  # copies are exact -> all robust


def test_bootstrap_and_recovery():
    y = np.repeat(np.arange(10), 20)
    good = y.copy()
    bad = y.copy(); bad[::4] = (bad[::4] + 1) % 10
    same = paired_bootstrap(y, good, good, n=200)
    assert same["delta"] == 0 and same["ci_low"] == 0 == same["ci_high"]
    better = paired_bootstrap(y, bad, good, n=200)
    assert better["delta"] > 0 and better["ci_low"] > 0
    rec = error_recovery(y, bad, good, pred_struct=good)
    assert rec == dict(rgb_errors=50, recovered=50, broken=0, net=50, struct_right_when_rgb_wrong=50)
    assert pd.Series(rec).ge(0).all()
