"""Synthetic checks for eval.label_noise (no dataset needed)."""

import numpy as np
import pandas as pd
import pytest

from eval.label_noise import (
    ADJACENT, align_by_id, class_thresholds, confident_flags, detection_report, flip_labels, group_folds, make_knn,
    make_lr, margin, nested_cleaning_eval, noise_scores, oof_proba, self_confidence, structured_benchmark,
)


def blobs(n_per=60, d=16, sep=3.0, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, sep, (10, d))
    y = np.repeat(np.arange(10), n_per)
    return centers[y] + rng.normal(0, 1, (len(y), d)), y


def test_align_by_id():
    vals = np.array([[1], [2], [3]])
    assert align_by_id(["c", "a"], ["a", "b", "c"], vals).ravel().tolist() == [3, 1]
    with pytest.raises(ValueError):
        align_by_id(["z"], ["a", "b", "c"], vals)
    with pytest.raises(ValueError):
        align_by_id(["a"], ["a", "a", "c"], vals)


def test_flip_labels_modes():
    y = np.repeat(np.arange(10), 50)
    noisy, f = flip_labels(y, 0.2, "random", seed=1)
    assert f.sum() == 100 and (noisy[f] != y[f]).all() and (noisy[~f] == y[~f]).all()
    assert all((f[y == k]).sum() == 10 for k in range(10))  # stratified per class
    noisy, f = flip_labels(y, 0.2, "class_dependent", seed=1)
    assert all(noisy[i] == ADJACENT[y[i]] for i in np.where(f)[0])


def test_scores_on_constructed_probs():
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.9, 0.05, 0.05], [0.2, 0.7, 0.1]])
    y = np.array([0, 1, 0, 0])  # last sample labelled 0 but looks like 1
    p10 = np.zeros((4, 10)); p10[:, :3] = p
    assert np.allclose(self_confidence(p10, y), [0.7, 0.8, 0.9, 0.2])
    assert np.allclose(margin(p10, y), [0.5, 0.7, 0.85, -0.5])
    t = class_thresholds(p10, y)
    assert np.isclose(t[0], (0.7 + 0.9 + 0.2) / 3) and np.isclose(t[1], 0.8)
    suspect, suggested = confident_flags(p10, y)
    assert suspect.tolist() == [False, False, False, False]  # 0.7 < t1=0.8: not confident enough
    suspect, suggested = confident_flags(p10, y, t=np.r_[0.5, 0.6, np.ones(8)])
    assert suspect.tolist() == [False, False, False, True] and suggested[3] == 1


def test_group_folds_keep_groups_together():
    y = np.repeat(np.arange(10), 30)
    groups = np.arange(len(y)) // 3
    f = group_folds(y, groups, 5)
    assert all(len(set(f[groups == g])) == 1 for g in np.unique(groups))
    assert set(f) == set(range(5))


def test_detection_finds_synthetic_flips():
    x, y = blobs()
    noisy, flipped = flip_labels(y, 0.1, "random", seed=2)
    folds = group_folds(noisy, np.arange(len(y)), 5)
    probs = [oof_proba(x, noisy, folds, make_lr()), oof_proba(x, noisy, folds, make_knn())]
    rep = detection_report(flipped, noise_scores(probs, noisy))
    assert rep["auroc_self_confidence"] > 0.95 and rep["cl_recall"] > 0.8


def test_nested_cleaning_never_reads_outer_validation_labels():
    x, y = blobs(n_per=40)
    noisy, flipped = flip_labels(y, 0.15, "random", seed=3)
    groups = np.arange(len(y))
    outer = group_folds(y, groups, 4)
    kw = dict(groups=groups, outer=outer, makers=[make_lr()], final_maker=make_lr(), y_eval=y)
    a = nested_cleaning_eval([x], noisy, **kw)
    scrambled = noisy.copy()
    va0 = outer == 0
    scrambled[va0] = (scrambled[va0] + 5) % 10  # change only fold-0 validation training labels
    b = nested_cleaning_eval([x], scrambled, **kw)
    pd.testing.assert_series_equal(a.iloc[0], b.iloc[0])
    assert a["removed"].gt(0).all()


def test_structured_benchmark_same_image_auroc():
    x, y = blobs(n_per=50)
    folds = group_folds(y, np.arange(len(y)), 5)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(y), 100, replace=False)
    x_ov = x[pick] + rng.normal(0, 0.3, (100, x.shape[1]))
    y_raw = np.array([ADJACENT[c] for c in y[pick]])
    res = structured_benchmark(x, y, folds, x_ov, y_raw, y[pick], folds[pick], make_lr())
    assert res["auroc_same_image"] > 0.9 and res["frac_raw_label_below_corrected"] > 0.9
