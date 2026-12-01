"""Training framework checks: folds invariants, augmentation, nets, end-to-end fit/resume/TTA, ensemble, submission."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from model import fit as F
from model.augment import AugConfig, augment, make_config
from model.nets import Classifier, create_backbone, param_groups

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- folds
@pytest.mark.skipif(not (ROOT / "artifacts/dataset/train.csv").exists(), reason="dataset not present")
def test_frozen_folds_invariants():
    from data.folds import load

    df = load()  # verifies manifest hashes and invariants
    assert df.id.is_unique and len(df) == 4328
    pool = df[df.role == "train"]
    assert set(pool.fold) == {0, 1, 2, 3, 4}
    assert (df[df.role.isin(["alien", "blank"])].fold == -1).all()
    cp = df[df.role == "overexposed_copy"]
    assert (cp.fold.to_numpy() == df.set_index("id").fold[cp.matched_id].to_numpy()).all()
    assert len(df[df.role == "alien_candidate"]) == 5


# ---------------------------------------------------------------- augmentation
def test_augment_ranges_determinism_and_flags():
    x = np.random.default_rng(0).uniform(0, 255, (64, 64, 3)).astype(np.float32)
    cfg = make_config("robust", p_blur=1.0)
    a1, ph1 = augment(x, cfg, np.random.default_rng(5))
    a2, ph2 = augment(x, cfg, np.random.default_rng(5))
    assert np.array_equal(a1, a2) and ph1 and ph2
    assert a1.dtype == np.float32 and a1.min() >= 0 and a1.max() <= 255 and a1.shape == x.shape
    g, ph = augment(x, AugConfig(dihedral=True), np.random.default_rng(1))
    assert not ph  # geometric only -> cached rotation/reflection-invariant features remain exact
    assert any(np.array_equal(g, np.rot90(x, k)) or np.array_equal(g, np.rot90(x, k)[:, ::-1]) for k in range(4))
    for field in ["p_blur", "p_exposure", "p_sky", "p_colour", "p_contrast", "p_noise", "p_stripe", "p_patch"]:
        y, ph = augment(x, AugConfig(dihedral=False, **{field: 1.0}), np.random.default_rng(2))
        assert ph and not np.allclose(y, x), field


def test_morphology_cache_exact_under_dihedral():
    from data.morphology import FEATURES, image_morphology

    yy, xx = np.mgrid[:256, :256] - 127.5
    img = 30 + 150 * np.exp(-np.hypot(xx / 30, yy / 12)) + np.random.default_rng(0).normal(0, 4, (256, 256))
    a = np.repeat(np.clip(img, 0, 255)[..., None], 3, -1).astype(np.float32)
    g, ph = augment(a, AugConfig(dihedral=True), np.random.default_rng(3))
    f0, f1 = image_morphology(a), image_morphology(g)
    assert not ph and np.allclose([f0[k] for k in FEATURES], [f1[k] for k in FEATURES], rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------- nets
def test_fusion_reduces_to_rgb_when_alpha_zero_and_groups_cover_params():
    torch.manual_seed(0)
    a01 = Classifier(create_backbone("resnet18", pretrained=False)).eval()
    a02 = Classifier(create_backbone("resnet18", pretrained=False), n_aux=35, alpha_init=0.0).eval()
    a02.backbone.load_state_dict(a01.backbone.state_dict()); a02.head.load_state_dict(a01.head.state_dict())
    x, aux = torch.randn(2, 3, 64, 64), torch.randn(2, 35)
    assert torch.allclose(a01(x), a02(x, aux), atol=1e-6)
    a02.set_feature_stats(torch.full((35,), 2.0), torch.full((35,), 3.0))
    assert torch.equal(a02.aux_mean, torch.full((35,), 2.0)) and "aux_mean" in a02.state_dict()
    groups = param_groups(a02, 0.05, 0.8)
    ids = [id(p) for g in groups for p in g["params"]]
    assert sorted(ids) == sorted(id(p) for p in a02.parameters()) and len(ids) == len(set(ids))
    assert {g.get("lr_scale", 1.0) for g in groups} - {1.0}  # layer decay produced scaled groups


# ---------------------------------------------------------------- end-to-end
@pytest.fixture
def tiny_world(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    (tmp_path / "train").mkdir()
    rows = []
    for i in range(100):
        y = i % 10
        img = rng.normal(40, 8, (64, 64, 3))
        img[20:44, 20:44, y % 3] += 60 + 12 * y  # weak class signal
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(tmp_path / "train" / f"t{i:03d}.png")
        rows.append(dict(id=f"t{i:03d}", role="train", group=f"g{i}", fold=i % 5, matched_id="", label=y))
    df = pd.DataFrame(rows)
    aux = pd.DataFrame(rng.normal(0, 1, (100, 35)), index=df.id, columns=[f"morph:f{k}" for k in range(35)])
    monkeypatch.setattr(F, "DATASET_DIR", tmp_path)
    monkeypatch.setattr(F, "load_folds", lambda v: df.copy())
    monkeypatch.setattr(F, "aux_table", lambda kind, split="train": aux)
    monkeypatch.setenv("REWARD_DEVICE", "cpu")
    return tmp_path, df


def cfg(tmp, **kw):
    base = dict(name="t", model="resnet18", pretrained=False, img_size=64, epochs=2, batch_size=8, num_workers=0, out_root=str(tmp / "runs"),
                aug_profile="robust", tta="d4", ema_decay=0.9, warmup_epochs=0.5)
    return F.RunConfig(**(base | kw))


def test_fit_a01_a02_outputs(tiny_world, monkeypatch):
    from model import leaderboard

    tmp, df = tiny_world
    for c in [cfg(tmp, name="a01"), cfg(tmp, name="a02", aux_features="morph", aux_mode="cached")]:
        res = F.run(c)
        d = tmp / "runs" / c.name / "fold0"
        for f in ["config.json", "history.csv", "checkpoint_best.pt", "metrics.json", "oof.csv", "confusion.csv", "curves.png"]:
            assert (d / f).exists(), f
        assert not (d / "checkpoint_last.pt").exists()  # removed after a completed run
        oof = pd.read_csv(d / "oof.csv")
        assert set(oof.id) == set(df[df.fold == 0].id) and np.allclose(oof[[f"p{k}" for k in range(10)]].sum(axis=1), 1, atol=1e-4)
        assert res["n_train"] == 80 and res["tta"] == "d4" and len(pd.read_csv(d / "history.csv")) == 2
        assert set(res["corruption_wf1"]) == set(F.CORRUPTIONS) and len(res["provenance"]["folds_sha256"]) == 64
    monkeypatch.setattr(leaderboard, "flagged_ids", lambda: set(df.id[::7]))
    lb = leaderboard.collect(tmp / "runs")
    assert sorted(lb.name) == ["a01", "a02"] and (lb.flagged_n > 0).all() and lb.corr_blur.notna().all()
    assert lb.f1_9.dtype == float and lb.f1_9.between(0, 1).all()


def test_fit_resumes_after_interruption(tiny_world, monkeypatch):
    tmp, _ = tiny_world
    real, calls = F.predict, {"n": 0}

    def crash_on_second_eval(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(F, "predict", crash_on_second_eval)
    with pytest.raises(KeyboardInterrupt):
        F.run(cfg(tmp, name="r", epochs=3))
    d = tmp / "runs" / "r" / "fold0"
    assert (d / "checkpoint_last.pt").exists() and len(pd.read_csv(d / "history.csv")) == 1
    monkeypatch.setattr(F, "predict", real)
    res = F.run(cfg(tmp, name="r", epochs=3))
    assert res["epochs_ran"] == 3 and len(pd.read_csv(d / "history.csv")) == 3


def test_ensemble_and_submission(tmp_path, monkeypatch):
    from model import ensemble, submit

    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(10), 20)
    ids = [f"t{i:03d}" for i in range(200)]
    monkeypatch.setattr(ensemble, "RUNS_DIR", tmp_path)
    for name, noise in [("good", 0.5), ("bad", 3.0)]:
        p = np.eye(10)[y] + rng.normal(0, noise, (200, 10))
        p = np.exp(p) / np.exp(p).sum(1, keepdims=True)
        for k in range(5):
            sel = np.arange(200) % 5 == k
            (tmp_path / name / f"fold{k}").mkdir(parents=True)
            o = pd.DataFrame({"id": np.array(ids)[sel], "label": y[sel], "fold": k})
            o[[f"p{c}" for c in range(10)]] = p[sel]
            o.to_csv(tmp_path / name / f"fold{k}" / "oof.csv", index=False)
    res = ensemble.evaluate(["good", "bad"])
    assert res["greedy_weights_all_oof"]["good"] > res["greedy_weights_all_oof"]["bad"]
    assert res["greedy_nested_oof_wf1"] >= res["single_oof_wf1"]["bad"]
    (tmp_path / "ds").mkdir()
    pd.DataFrame({"id": ids, "label": 0}).to_csv(tmp_path / "ds" / "sample_submission.csv", index=False)
    monkeypatch.setattr(submit, "DATASET_DIR", tmp_path / "ds")
    probs = pd.DataFrame(np.eye(10)[y], columns=[f"p{c}" for c in range(10)]).assign(id=ids).iloc[::-1]
    s = submit.write_submission(probs, tmp_path / "sub.csv")
    back = pd.read_csv(tmp_path / "sub.csv")
    assert list(back.columns) == ["id", "label"] and back.id.tolist() == ids and (back.label == y).all()
    with pytest.raises(KeyError):
        submit.write_submission(probs.iloc[1:], tmp_path / "bad.csv")
