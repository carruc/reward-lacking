"""Out-of-fold noisy-label detection utilities (Phase 02).

Everything here is model-agnostic and works on per-image feature matrices (e.g. frozen general-purpose
embeddings from ``data.artifacts.embed``) or on externally produced OOF logits aligned by image id.
Artifact/exposure features are deliberately NOT inputs: the detector must find wrong labels from image
content alone.

Leakage rules implemented here:
- OOF predictions use group-aware folds (near-duplicate star fields share a group).
- ``nested_cleaning_eval`` makes every cleaning decision from an inner OOF *inside* the outer training
  fold; the outer validation fold is never scored, cleaned, or used to pick anything.
- ``structured_benchmark`` scores each overexposed copy only with models whose training folds exclude
  the copy's matched original.

Folds built with ``group_folds`` are PROVISIONAL until the team's official ``clean_folds.csv`` is verified.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.cleaning import _UnionFind
from eval.metrics import compute_classification_metrics

NUM_CLASSES = 10
# Morphologically adjacent classes used for class-dependent synthetic flips (documented assumption).
ADJACENT = {0: 1, 1: 0, 2: 3, 3: 2, 4: 3, 5: 6, 6: 7, 7: 6, 8: 9, 9: 8}

ModelFactory = Callable[[], object]


def make_lr(c: float = 0.5) -> ModelFactory:
    """Standardised multinomial logistic regression."""
    return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))


def make_knn(k: int = 15) -> ModelFactory:
    """Cosine k-NN with distance weighting (different inductive bias from LR)."""
    return lambda: KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance")


# ---------------------------------------------------------------- alignment and folds
def align_by_id(ids: Sequence[str], source_ids: Sequence[str], values: np.ndarray) -> np.ndarray:
    """Reorder ``values`` (rows keyed by ``source_ids``) to ``ids``; error on duplicates or missing ids."""
    src = pd.Index(np.asarray(source_ids, dtype=str))
    if src.has_duplicates:
        raise ValueError(f"source ids contain {int(src.duplicated().sum())} duplicates")
    pos = src.get_indexer(np.asarray(ids, dtype=str))
    if (pos < 0).any():
        raise ValueError(f"{int((pos < 0).sum())} ids have no row in the source (e.g. {np.asarray(ids)[pos < 0][:3].tolist()})")
    return np.asarray(values)[pos]


def duplicate_groups(ring: np.ndarray, thr: float = 0.90) -> np.ndarray:
    """Union-find groups of border-ring near-duplicates (same rule as ``data.cleaning``)."""
    v = ring.astype(np.float32) / np.sqrt(ring.shape[1])
    i, j = np.where(np.triu(v @ v.T > thr, 1))
    uf = _UnionFind(len(v))
    for a, b in zip(i.tolist(), j.tolist(), strict=True):
        uf.union(a, b)
    return np.array([uf.find(k) for k in range(len(v))])


def group_folds(y: np.ndarray, groups: np.ndarray, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Fold index per sample from StratifiedGroupKFold (PROVISIONAL unless matched to official folds)."""
    folds = np.full(len(y), -1)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, va) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        folds[va] = k
    return folds


def oof_proba(x: np.ndarray, y: np.ndarray, folds: np.ndarray, make_model: ModelFactory) -> np.ndarray:
    """Out-of-fold class probabilities (N, NUM_CLASSES) for the given fold assignment."""
    p = np.zeros((len(y), NUM_CLASSES))
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        m = make_model().fit(x[tr], y[tr])
        p[np.ix_(va, m.classes_)] = m.predict_proba(x[va])
    return p


# ---------------------------------------------------------------- scores
def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def self_confidence(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """p(given label); low = suspicious."""
    return p[np.arange(len(y)), y]


def margin(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """p(given) - max p(other); negative = another class preferred."""
    other = p.copy()
    other[np.arange(len(y)), y] = -np.inf
    return self_confidence(p, y) - other.max(1)


def class_thresholds(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Confident-learning per-class threshold t_k = mean p_k over samples labelled k."""
    return np.array([p[y == k, k].mean() if (y == k).any() else 1.0 for k in range(p.shape[1])])


def confident_flags(p: np.ndarray, y: np.ndarray, t: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Confident-joint off-diagonal: some other class k has p_k >= t_k and beats the given label.

    Returns (is_suspect, suggested_label).
    """
    t = class_thresholds(p, y) if t is None else t
    above = np.where(p >= t[None, :], p, -np.inf)
    above[np.arange(len(y)), y] = -np.inf
    best = above.argmax(1)
    suspect = np.isfinite(above.max(1)) & (p[np.arange(len(y)), best] > self_confidence(p, y))
    return suspect, np.where(suspect, best, y)


def disagreement(probs: Sequence[np.ndarray], y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(fraction of models whose argmax != given label, std across models of p(given label))."""
    pred_wrong = np.mean([p.argmax(1) != y for p in probs], axis=0)
    sc_std = np.std([self_confidence(p, y) for p in probs], axis=0)
    return pred_wrong, sc_std


def noise_scores(probs: Sequence[np.ndarray], y: np.ndarray) -> pd.DataFrame:
    """All per-sample scores from one or more OOF probability matrices. Higher ``suspicion`` = more suspect."""
    pm = np.mean(probs, axis=0)
    suspect, suggested = confident_flags(pm, y)
    wrong, sc_std = disagreement(probs, y)
    return pd.DataFrame({
        "self_confidence": self_confidence(pm, y), "margin": margin(pm, y),
        "cl_suspect": suspect, "suggested_label": suggested,
        "model_disagreement": wrong, "self_confidence_std": sc_std,
        "suspicion": 1 - self_confidence(pm, y),
    })


def detection_report(is_noisy: np.ndarray, scores: pd.DataFrame) -> dict:
    """AUROC of continuous scores and precision/recall of the confident-learning flag against known noise."""
    out = {"n": int(len(is_noisy)), "noisy": int(is_noisy.sum())}
    if 0 < is_noisy.sum() < len(is_noisy):
        out |= {f"auroc_{c}": float(roc_auc_score(is_noisy, s)) for c, s in
                [("self_confidence", -scores["self_confidence"]), ("margin", -scores["margin"]),
                 ("disagreement", scores["model_disagreement"] + 1e-3 * scores["suspicion"])]}
    f = scores["cl_suspect"].to_numpy()
    out |= {"cl_flagged": int(f.sum()), "cl_precision": float((f & is_noisy).sum() / max(f.sum(), 1)),
            "cl_recall": float((f & is_noisy).sum() / max(is_noisy.sum(), 1))}
    return out


# ---------------------------------------------------------------- synthetic noise
def flip_labels(y: np.ndarray, rate: float, mode: str = "random", seed: int = 0,
                adjacent: dict[int, int] = ADJACENT) -> tuple[np.ndarray, np.ndarray]:
    """Flip a ``rate`` fraction of labels, stratified per class.

    ``random``: uniformly to any other class. ``class_dependent``: to the morphologically adjacent class.
    Returns (noisy_labels, flipped_mask).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    flipped = np.zeros(len(y), bool)
    for k in np.unique(y):
        idx = np.where(y == k)[0]
        flipped[rng.choice(idx, int(round(rate * len(idx))), replace=False)] = True
    noisy = y.copy()
    if mode == "random":
        shift = rng.integers(1, NUM_CLASSES, flipped.sum())
        noisy[flipped] = (y[flipped] + shift) % NUM_CLASSES
    elif mode == "class_dependent":
        noisy[flipped] = [adjacent[int(c)] for c in y[flipped]]
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return noisy, flipped


# ---------------------------------------------------------------- leakage-safe evaluation
def nested_cleaning_eval(xs: Sequence[np.ndarray], y_train: np.ndarray, y_eval: np.ndarray, groups: np.ndarray,
                         outer: np.ndarray, makers: Sequence[ModelFactory], final_maker: ModelFactory,
                         rule: str = "cl", drop_frac: float = 0.05, inner_splits: int = 4, seed: int = 42,
                         is_noisy: np.ndarray | None = None) -> pd.DataFrame:
    """Per outer fold: baseline vs cleaned weighted F1 on the untouched outer validation fold.

    ``xs[m]`` is the feature matrix for detector model ``makers[m]``; the final classifier uses ``xs[0]``.
    ``y_train`` are the (possibly noisy) training labels, ``y_eval`` the labels used for scoring validation.
    Cleaning (``rule='cl'`` confident-learning flags, or ``'frac'`` lowest self-confidence ``drop_frac``)
    is decided from an inner group-aware OOF computed only on the outer training fold.
    """
    rows = []
    for k in np.unique(outer):
        tr, va = np.where(outer != k)[0], np.where(outer == k)[0]
        inner = group_folds(y_train[tr], groups[tr], inner_splits, seed)
        probs = [oof_proba(x[tr], y_train[tr], inner, mk) for x, mk in zip(xs, makers, strict=True)]
        sc = noise_scores(probs, y_train[tr])
        if rule == "cl":
            drop = sc["cl_suspect"].to_numpy()
        elif rule == "frac":
            drop = sc["self_confidence"].rank(method="first").to_numpy() <= int(drop_frac * len(tr))
        else:
            raise ValueError(rule)
        x0 = xs[0]
        base = final_maker().fit(x0[tr], y_train[tr]).predict(x0[va])
        clean = final_maker().fit(x0[tr[~drop]], y_train[tr[~drop]]).predict(x0[va])
        row = dict(fold=int(k), n_train=len(tr), removed=int(drop.sum()),
                   wf1_baseline=compute_classification_metrics(y_eval[va], base)["weighted_f1"],
                   wf1_cleaned=compute_classification_metrics(y_eval[va], clean)["weighted_f1"])
        if is_noisy is not None:
            nz = is_noisy[tr]
            row |= dict(removed_precision=float((drop & nz).sum() / max(drop.sum(), 1)),
                        removed_recall=float((drop & nz).sum() / max(nz.sum(), 1)))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["delta"] = df["wf1_cleaned"] - df["wf1_baseline"]
    return df


def structured_benchmark(x_clean: np.ndarray, y_clean: np.ndarray, folds_clean: np.ndarray,
                         x_ov: np.ndarray, y_raw: np.ndarray, y_true: np.ndarray, matched_fold: np.ndarray,
                         make_model: ModelFactory) -> dict:
    """Overexposed label-swapped copies as a structured-noise benchmark.

    Each copy is scored by the model trained on clean folds != its matched original's fold (no leakage).
    ``auroc_same_image``: wrong (raw) vs correct (corrected) label on the SAME images, so exposure is held
    constant. ``auroc_vs_clean_val``: raw-labelled copies vs clean validation images (exposure-confounded).
    """
    sc_raw, sc_true, sc_clean_va = np.zeros(len(y_raw)), np.zeros(len(y_raw)), []
    for k in np.unique(folds_clean):
        m = make_model().fit(x_clean[folds_clean != k], y_clean[folds_clean != k])
        p_ov = np.zeros((len(y_raw), NUM_CLASSES))
        sel = matched_fold == k
        p_ov[np.ix_(sel, m.classes_)] = m.predict_proba(x_ov[sel])
        sc_raw[sel] = p_ov[sel, y_raw[sel]]
        sc_true[sel] = p_ov[sel, y_true[sel]]
        va = folds_clean == k
        p_va = np.zeros((va.sum(), NUM_CLASSES))
        p_va[:, m.classes_] = m.predict_proba(x_clean[va])
        sc_clean_va.append(self_confidence(p_va, y_clean[va]))
    sc_clean_va = np.concatenate(sc_clean_va)
    pair = np.r_[np.ones(len(sc_raw)), np.zeros(len(sc_true))]
    mix = np.r_[np.ones(len(sc_raw)), np.zeros(len(sc_clean_va))]
    return dict(n_overexposed=int(len(y_raw)),
                auroc_same_image=float(roc_auc_score(pair, -np.r_[sc_raw, sc_true])),
                auroc_vs_clean_val=float(roc_auc_score(mix, -np.r_[sc_raw, sc_clean_va])),
                frac_raw_label_below_corrected=float((sc_raw < sc_true).mean()),
                median_p_raw=float(np.median(sc_raw)), median_p_corrected=float(np.median(sc_true)))
