"""Leakage-safe linear/MLP probes on fixed features: structural, frozen CNN embeddings, and their fusion (Phase 03).

Protocol: ``notes/phase03-structural-fusion-protocol.md``. Everything that is fitted (scaling, PCA, exposure-robust feature
screening, hyperparameters) is fitted inside each outer training fold; hyperparameters by group-aware inner CV on weighted F1.
Views (blurred / rotated validation images) are only ever *predicted*, never fitted. No test images are used.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from data.audit import ARTIFACTS_DIR, DATASET_DIR, load_aligned, save_aligned
from data.morphology import FEATURES, image_morphology
from eval.metrics import compute_classification_metrics

FUSION_DIR = ARTIFACTS_DIR / "fusion"
NUM_CLASSES = 10
EMBEDDERS = {"convnext": "convnext_tiny.fb_in1k", "resnet": "resnet50.a1_in1k"}
FAMILIES = {
    "geometry": ["centroid_offset", "ellipticity", "elongation", "seg_area_frac"],
    "radial": ["r20", "r50", "r80"] + [f"sb_rel_{k}" for k in range(8)],
    "cas": ["concentration", "asymmetry", "smoothness"],
    "gini_m20": ["gini", "m20"],
    "gradient": ["grad_radial", "grad_spiral", "grad_entropy"],
    "fourier": [f for f in FEATURES if f.startswith("fourier_")],
}
ROBUST_RHO = 0.90  # pre-registered exposure-robustness threshold
PCA_DIM = 256
LR_C = [0.001, 0.01, 0.1, 1.0, 10.0]
MLP_ALPHA = [1e-3, 1e-2, 1e-1, 1.0]
VIEWS = ("orig", "blur1", "blur2", "rot90", "rot45")


# ---------------------------------------------------------------- views
def apply_view(a: np.ndarray, view: str) -> np.ndarray:
    """HxWx3 uint8 -> float32 HxWx3 in [0, 255]. rot90 is exact; rot45 interpolates (reflect padding)."""
    x = a.astype(np.float32)
    if view == "orig":
        return x
    if view in ("blur1", "blur2"):
        s = float(view[-1])
        return ndi.gaussian_filter(x, (s, s, 0))
    if view == "rot90":
        return np.ascontiguousarray(np.rot90(x))
    if view == "rot45":
        return np.clip(ndi.rotate(x, 45, axes=(0, 1), reshape=False, order=3, mode="reflect"), 0, 255)
    raise ValueError(view)


def _struct_one(args: tuple) -> list[float]:
    split, iid, view, root = args
    with Image.open(root / split / f"{iid}.png") as im:
        a = np.asarray(im.convert("RGB"))
    f = image_morphology(apply_view(a, view))
    return [f[k] for k in FEATURES]


def view_features(rows: pd.DataFrame, view: str, root: Path = DATASET_DIR, out_dir: Path = FUSION_DIR, force: bool = False) -> dict:
    """Structural features and both CNN embeddings of ``rows`` (``split``, ``id``) under ``view``, cached by id."""
    from data.artifacts import embed  # heavy import (timm/torch) only when needed

    out = {}
    path = out_dir / f"struct_{view}.npz"
    if path.exists() and not force:
        out["struct"] = load_aligned(path, rows["id"])
    else:
        with ProcessPoolExecutor() as ex:
            vals = list(ex.map(_struct_one, [(s, i, view, root) for s, i in zip(rows["split"], rows["id"], strict=True)], chunksize=32))
        out["struct"] = np.asarray(vals, dtype=np.float64)
        save_aligned(path, rows["id"], out["struct"])
    for key, name in EMBEDDERS.items():
        out[key] = embed(rows, name, root=root, out_dir=out_dir, force=force, transform=partial(apply_view, view=view), tag=f"_{view}")
    return out


# ---------------------------------------------------------------- model specification
@dataclass(frozen=True)
class Spec:
    """``emb``: embedding keys; ``struct``: None | 'all' | 'robust' | tuple of feature names; ``clf``: 'lr' | 'mlp'."""

    name: str
    emb: tuple[str, ...] = ()
    struct: str | tuple[str, ...] | None = None
    clf: str = "lr"


def struct_columns(spec: Spec, robust: list[str] | None = None) -> list[str]:
    if spec.struct is None:
        return []
    if spec.struct == "all":
        return list(FEATURES)
    if spec.struct == "robust":
        if robust is None:
            raise ValueError("robust columns required")
        return robust
    return list(spec.struct)


def build_matrix(feats: dict, spec: Spec, cols: list[str]) -> tuple[np.ndarray, int]:
    """Concatenate embeddings (first) and the selected structural columns. Returns (X, n_embedding_columns)."""
    parts = [feats[k] for k in spec.emb]
    n_emb = sum(p.shape[1] for p in parts)
    if cols:
        parts.append(feats["struct"][:, [FEATURES.index(c) for c in cols]])
    return np.hstack(parts).astype(np.float64), n_emb


def make_estimator(n_emb: int, n_struct: int, clf: str, seed: int = 0) -> tuple[Pipeline, dict]:
    """Scaler (+PCA for embeddings) per block, then LR or a one-hidden-layer MLP. Returns (pipeline, param grid)."""
    blocks = []
    if n_emb:
        blocks.append(("emb", make_pipeline(StandardScaler(), PCA(min(PCA_DIM, n_emb), random_state=seed)), slice(0, n_emb)))
    if n_struct:
        blocks.append(("struct", StandardScaler(), slice(n_emb, n_emb + n_struct)))
    pre = ColumnTransformer(blocks)
    if clf == "lr":
        return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000))]), {"clf__C": LR_C}
    if clf == "mlp":
        mlp = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, max_iter=500, random_state=seed)
        return Pipeline([("pre", pre), ("clf", mlp)]), {"clf__alpha": MLP_ALPHA}
    raise ValueError(clf)


def robust_columns(struct_copy: np.ndarray, struct_orig: np.ndarray, rho: float = ROBUST_RHO) -> list[str]:
    """Structural features whose copy-vs-original Spearman correlation is >= ``rho`` (pairs given by the caller)."""
    keep = []
    for j, k in enumerate(FEATURES):
        r = spearmanr(struct_copy[:, j], struct_orig[:, j]).statistic
        if np.isfinite(r) and r >= rho:
            keep.append(k)
    return keep


# ---------------------------------------------------------------- cross-validation
def run_cv(spec: Spec, views: dict[str, dict], y: np.ndarray, groups: np.ndarray, folds: np.ndarray,
           ov: dict | None = None, inner_splits: int = 3, seed: int = 0, n_jobs: int = -1) -> dict:
    """Outer CV over ``folds``; returns OOF probabilities for every view and for the overexposed copies.

    ``views[v]`` holds features of the pool rows (aligned with ``y``); only ``views['orig']`` training rows are fitted.
    ``ov`` = {"feats": features of copies, "fold": fold of each copy's matched original, "orig_idx": pool row of that original}.
    """
    proba = {v: np.zeros((len(y), NUM_CLASSES)) for v in views}
    ov_proba = None if ov is None else np.zeros((len(ov["fold"]), NUM_CLASSES))
    info = []
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        robust = None
        if spec.struct == "robust":
            pairs = ov["fold"] != k  # originals in the training folds only
            robust = robust_columns(ov["feats"]["struct"][pairs], views["orig"]["struct"][ov["orig_idx"][pairs]])
        cols = struct_columns(spec, robust)
        x_tr, n_emb = build_matrix(views["orig"], spec, cols)
        est, grid = make_estimator(n_emb, len(cols), spec.clf, seed)
        cv = StratifiedGroupKFold(inner_splits, shuffle=True, random_state=seed)
        gs = GridSearchCV(est, grid, scoring="f1_weighted", cv=cv, n_jobs=n_jobs).fit(x_tr[tr], y[tr], groups=groups[tr])
        for v, feats in views.items():
            proba[v][va] = gs.predict_proba(build_matrix(feats, spec, cols)[0][va])
        if ov is not None:
            sel = ov["fold"] == k
            if sel.any():
                ov_proba[sel] = gs.predict_proba(build_matrix(ov["feats"], spec, cols)[0][sel])
        info.append(dict(fold=int(k), best=gs.best_params_, inner_wf1=float(gs.best_score_), n_struct=len(cols),
                         struct_cols=cols if spec.struct == "robust" else None, model=gs.best_estimator_))
    return dict(spec=spec, proba=proba, ov_proba=ov_proba, folds=info)


# ---------------------------------------------------------------- reporting
def metrics(y: np.ndarray, proba: np.ndarray) -> dict:
    return compute_classification_metrics(y, proba.argmax(1))


def per_fold_wf1(y: np.ndarray, proba: np.ndarray, folds: np.ndarray) -> pd.Series:
    pred = proba.argmax(1)
    return pd.Series({int(k): compute_classification_metrics(y[folds == k], pred[folds == k])["weighted_f1"] for k in np.unique(folds)})


def paired_bootstrap(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """Image-level paired bootstrap of WF1(b) - WF1(a). Returns point estimate and 95 % percentile CI."""
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(seed)
    labels = list(range(NUM_CLASSES))
    wf1 = lambda yy, pp: f1_score(yy, pp, labels=labels, average="weighted", zero_division=0)
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        d[i] = wf1(y[idx], pred_b[idx]) - wf1(y[idx], pred_a[idx])
    return dict(delta=float(wf1(y, pred_b) - wf1(y, pred_a)), ci_low=float(np.quantile(d, 0.025)), ci_high=float(np.quantile(d, 0.975)))


def error_recovery(y: np.ndarray, pred_rgb: np.ndarray, pred_fused: np.ndarray, pred_struct: np.ndarray | None = None) -> dict:
    """How the fused model changes the RGB-only model's errors."""
    wrong, right = pred_rgb != y, pred_rgb == y
    out = dict(rgb_errors=int(wrong.sum()), recovered=int((wrong & (pred_fused == y)).sum()),
               broken=int((right & (pred_fused != y)).sum()))
    out["net"] = out["recovered"] - out["broken"]
    if pred_struct is not None:
        out["struct_right_when_rgb_wrong"] = int((wrong & (pred_struct == y)).sum())
    return out
