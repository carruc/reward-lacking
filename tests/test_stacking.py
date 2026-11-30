"""Synthetic checks for model.stacking: provenance, strict nesting, leakage invariance, fusion, gate, bootstrap."""

import numpy as np
import pandas as pd
import pytest

from model.stacking import (
    ProvenanceError, assemble, group_bootstrap, meta_cv, targets_met, team_oof_to_blocks, validate_provenance,
)

K = 5


def world(n_per=50, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(10), n_per)
    ids = np.array([f"img_{i:04d}" for i in range(len(y))])
    folds = np.tile(np.arange(K), len(y) // K)
    rng.shuffle(folds)
    fold_of, y_of = pd.Series(folds, index=ids), pd.Series(y, index=ids)
    group_of = pd.Series(np.arange(len(y)) // 2, index=ids)
    strength = np.where(np.arange(10) < 5, 3.0, 0.3)  # base model good on 0-4, poor on 5-9

    def logits(sel, noise_seed):
        r = np.random.default_rng(noise_seed)
        return np.eye(10)[y[sel]] * strength[y[sel]][:, None] + r.normal(0, 1, (sel.sum(), 10))

    rows, man = [], []
    for k in range(K):
        blocks = [(-1, k)] + [(j, j) for j in range(K) if j != k]
        for inner, target in blocks:
            sel = folds == target
            f = pd.DataFrame(logits(sel, 100 * k + inner + 7), columns=[f"f_{c}" for c in range(10)])
            rows.append(f.assign(model="cnn", outer=k, inner=inner, id=ids[sel]))
            man.append(dict(model="cnn", outer=k, inner=inner, train_folds=",".join(str(f) for f in range(K) if f not in (k, target))))
    table = pd.concat(rows, ignore_index=True)
    extra = pd.DataFrame(rng.normal(0, 1, (len(y), 6)), index=ids, columns=[f"m{i}" for i in range(6)])
    extra.iloc[:, 0] += np.where(y >= 5, y - 4, 0) * 1.5  # structural signal for classes 5-9
    extra.iloc[:, 1] += np.where(y >= 5, (y % 2) * 3, 0)
    return table, pd.DataFrame(man), fold_of, y_of, group_of, extra


def test_valid_nested_table_passes():
    table, man, fold_of, *_ = world()
    assert validate_provenance(table, man, fold_of) == []


def test_provenance_catches_leaks_and_gaps():
    table, man, fold_of, *_ = world()
    bad = man.copy()
    bad.loc[(bad.outer == 0) & (bad.inner == -1), "train_folds"] = "0,1,2,3,4"
    with pytest.raises(ProvenanceError, match="includes the outer"):
        validate_provenance(table, bad, fold_of)
    moved = table.copy()
    i = moved.index[(moved.outer == 1) & (moved.inner == 2)][0]
    moved.loc[i, "id"] = fold_of.index[fold_of == 3][0]
    with pytest.raises(ProvenanceError):
        validate_provenance(moved, man, fold_of)
    ordinary = table[table.inner == -1]
    with pytest.raises(ProvenanceError, match="nested"):
        validate_provenance(ordinary, man[man.inner == -1], fold_of)
    notes = validate_provenance(ordinary, man[man.inner == -1], fold_of, require_nested=False)
    assert len(notes) == K


def test_assemble_nested_vs_leaky():
    table, _, fold_of, *_ = world()
    tr, ev = assemble(table, ["cnn"], 0, fold_of, nested=True)
    assert not set(tr.index) & set(fold_of.index[fold_of == 0])
    assert set(ev.index) == set(fold_of.index[fold_of == 0])
    inner_vals = table[(table.outer == 0) & (table.inner != -1)].set_index("id").loc[tr.index, "f_0"].to_numpy()
    np.testing.assert_array_equal(tr["cnn:f_0"].to_numpy(), inner_vals)
    tr_leaky, _ = assemble(table, ["cnn"], 0, fold_of, nested=False)
    ordinary_vals = table[(table.inner == -1)].set_index("id").loc[tr_leaky.index, "f_0"].to_numpy()
    np.testing.assert_array_equal(tr_leaky["cnn:f_0"].to_numpy(), ordinary_vals)


def test_fusion_recovers_structural_signal_and_is_leakage_invariant():
    table, _, fold_of, y_of, group_of, extra = world()
    a = meta_cv(table, ["cnn"], fold_of, y_of, group_of)
    b = meta_cv(table, ["cnn"], fold_of, y_of, group_of, extra=extra)
    ids = a["proba"].index
    y = y_of[ids].to_numpy()
    boot = group_bootstrap(y, a["proba"].to_numpy().argmax(1), b["proba"].loc[ids].to_numpy().argmax(1), group_of[ids].to_numpy(), n=300)
    assert boot["delta"] > 0.05 and boot["ci_low"] > 0
    y2 = y_of.copy()
    f0 = fold_of.index[fold_of == 0]
    y2[f0] = (y2[f0] + 3) % 10  # relabel the outer-validation fold only
    c = meta_cv(table, ["cnn"], fold_of, y2, group_of, extra=extra)
    pd.testing.assert_frame_equal(b["proba"].loc[f0], c["proba"].loc[f0])


def test_confidence_gate():
    table, _, fold_of, y_of, group_of, extra = world()
    g = meta_cv(table, ["cnn"], fold_of, y_of, group_of, extra=extra, gate=True)
    p = g["proba"].to_numpy()
    assert np.allclose(p.sum(1), 1) and {"tau", "frac_gated_to_fused"} <= set(g["folds"].columns)
    base = meta_cv(table, ["cnn"], fold_of, y_of, group_of)
    from sklearn.metrics import f1_score
    ids = g["proba"].index
    wf1 = lambda r: f1_score(y_of[ids], r["proba"].loc[ids].to_numpy().argmax(1), average="weighted")
    assert wf1(g) > wf1(base)


def test_team_adapter_requires_matching_hash(tmp_path):
    cf = pd.DataFrame({"id": ["a", "b", "c", "d"], "label": [0, 1, 0, 1], "fold": [0, 1, 0, 1]})
    path = tmp_path / "clean_folds.csv"
    cf.to_csv(path, index=False)
    from model.stacking import sha256
    oof = np.arange(8, dtype=float).reshape(4, 2)
    table, man = team_oof_to_blocks(oof, path, sha256(path), "convnext_large")
    assert table.set_index("id").loc["c", "f_1"] == 5 and table.set_index("id").loc["c", "outer"] == 0
    assert man.set_index("outer").loc[1, "train_folds"] == "0"
    with pytest.raises(ProvenanceError, match="sha256"):
        team_oof_to_blocks(oof, path, "0" * 64, "convnext_large")


def test_group_bootstrap_and_targets():
    y = np.repeat(np.arange(10), 10)
    groups = np.arange(100) // 4
    same = group_bootstrap(y, y, y, groups, n=100)
    assert same == dict(delta=0.0, ci_low=0.0, ci_high=0.0)
    assert targets_met(pd.Series([0.01] * 5), {"ci_low": 0.001})["met"]
    assert not targets_met(pd.Series([0.01, 0.01, 0.01, -0.01, -0.01]), {"ci_low": 0.001})["met"]
    assert not targets_met(pd.Series([0.01] * 5), {"ci_low": -0.001})["met"]


def test_embedding_path_with_in_fold_pca():
    table, _, fold_of, y_of, group_of, extra = world()
    r = meta_cv(table, ["cnn"], fold_of, y_of, group_of, extra=extra, pca=4)
    assert r["proba"].shape == (len(fold_of), 10) and r["nested"]
