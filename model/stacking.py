"""Strictly nested stacking of team fine-tuned predictions with structural features (Phase 04).

Protocol: ``notes/phase04-finetuned-fusion-protocol.md``.

Predictions arrive as a long table ``model, outer, inner, id, f_0..f_{d-1}``:
- ``inner == -1``: outer-evaluation block — fold-``outer`` images scored by a model trained on all folds != outer;
- ``inner == j``: inner block — fold-``j`` images scored by a model trained on folds not in {outer, j}.
For outer fold k the meta-classifier trains on the inner blocks (k, j != k) and is evaluated on the block (k, -1), so no base
model behind any meta-training feature has seen fold k. ``nested=False`` instead reuses the ordinary OOF blocks of the other
folds as meta-training features; that path is LEAKY (those base models saw fold k) and only for diagnostics.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

NUM_CLASSES = 10
META_C = [0.001, 0.01, 0.1, 1.0, 10.0]
GATE_QUANTILES = np.linspace(0.0, 0.9, 10)  # tau candidates: quantiles of the baseline's max-probability


class ProvenanceError(ValueError):
    """A prediction block could have seen an image it predicts, or alignment is ambiguous."""


def fcols(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c.startswith("f_")]


# ---------------------------------------------------------------- adapters
def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def team_oof_to_blocks(oof: np.ndarray, clean_folds: Path, expected_sha256: str, model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Positional team OOF array (rows = ``clean_folds.csv`` rows) -> outer-evaluation blocks with explicit ids.

    Refuses unless ``clean_folds.csv`` has the expected hash, because the team arrays carry no ids.
    """
    got = sha256(clean_folds)
    if got != expected_sha256:
        raise ProvenanceError(f"clean_folds.csv sha256 {got} != expected {expected_sha256}; positional rows cannot be trusted")
    cf = pd.read_csv(clean_folds)
    if len(cf) != len(oof):
        raise ProvenanceError(f"{len(oof)} OOF rows vs {len(cf)} rows in clean_folds.csv")
    folds = sorted(cf["fold"].unique())
    table = pd.DataFrame(oof, columns=[f"f_{i}" for i in range(oof.shape[1])])
    table.insert(0, "id", cf["id"].astype(str).to_numpy())
    table.insert(0, "inner", -1)
    table.insert(0, "outer", cf["fold"].to_numpy())
    table.insert(0, "model", model)
    manifest = pd.DataFrame({"model": model, "outer": folds, "inner": -1,
                             "train_folds": [",".join(str(f) for f in folds if f != k) for k in folds]})
    return table, manifest


# ---------------------------------------------------------------- provenance
def validate_provenance(table: pd.DataFrame, manifest: pd.DataFrame, fold_of: pd.Series, require_nested: bool = True) -> list[str]:
    """Check every block against the folds; raise ``ProvenanceError`` listing all problems.

    ``fold_of`` maps image id -> official fold (eval-only rows such as overexposed copies map to their original's fold).
    Returns informational notes (e.g. missing inner blocks when ``require_nested=False``).
    """
    problems, notes = [], []
    folds = sorted(set(fold_of.unique()))
    if table.duplicated(["model", "outer", "inner", "id"]).any():
        problems.append("duplicate (model, outer, inner, id) rows")
    unknown = set(table["id"]) - set(fold_of.index)
    if unknown:
        problems.append(f"{len(unknown)} ids not in the fold map, e.g. {sorted(unknown)[:3]}")
    man = manifest.set_index(["model", "outer", "inner"])["train_folds"]
    for (model, outer, inner), block in table.groupby(["model", "outer", "inner"]):
        key = (model, int(outer), int(inner))
        if key not in man.index:
            problems.append(f"{key}: no manifest row")
            continue
        trained = {int(f) for f in str(man[key]).split(",") if f != ""}
        target = int(outer) if inner == -1 else int(inner)
        if int(outer) in trained or target in trained:
            problems.append(f"{key}: base model trained on folds {sorted(trained)} includes the outer or predicted fold")
        wrong = block["id"].map(fold_of) != target
        if wrong.any():
            problems.append(f"{key}: {int(wrong.sum())} predicted ids are not in fold {target}")
        if inner != -1 and int(inner) == int(outer):
            problems.append(f"{key}: inner fold equals outer fold")
    for model in table["model"].unique():
        t = table[table["model"] == model]
        for k in folds:
            ev = set(t[(t.outer == k) & (t.inner == -1)]["id"])
            missing_ev = set(fold_of.index[fold_of == k]) - ev
            if missing_ev:
                problems.append(f"{model} outer {k}: {len(missing_ev)} fold-{k} ids lack an outer-evaluation prediction")
            inner_ids = set(t[(t.outer == k) & (t.inner != -1)]["id"])
            missing_in = set(fold_of.index[fold_of != k]) - inner_ids
            if missing_in:
                msg = f"{model} outer {k}: {len(missing_in)} training ids lack an inner (nested) prediction"
                (problems if require_nested else notes).append(msg)
    if problems:
        raise ProvenanceError("; ".join(problems))
    return notes


# ---------------------------------------------------------------- assembly
def assemble(table: pd.DataFrame, models: Sequence[str], outer: int, fold_of: pd.Series, nested: bool = True
             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(meta-train, meta-eval) frames indexed by id, with model features side by side in ``models`` order."""
    def block(rows: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for m in models:
            r = rows[rows["model"] == m].set_index("id")[fcols(rows)]
            parts.append(r.add_prefix(f"{m}:"))
        return pd.concat(parts, axis=1, join="inner")

    t = table[table["model"].isin(models)]
    ev = block(t[(t.outer == outer) & (t.inner == -1)])
    if nested:
        tr = block(t[(t.outer == outer) & (t.inner != -1)])
    else:  # LEAKY: ordinary OOF of the other folds, produced by models that were trained on fold `outer`
        tr = block(t[(t.inner == -1) & (t.outer != outer)])
    if set(tr.index) & set(fold_of.index[fold_of == outer]):
        raise ProvenanceError(f"outer {outer}: meta-training rows include fold-{outer} images")
    return tr, ev


def _estimator(n_base: int, n_extra: int, pca: int | None) -> Pipeline:
    base = make_pipeline(StandardScaler(), PCA(min(pca, n_base), random_state=0)) if pca else StandardScaler()
    blocks = [("base", base, slice(0, n_base))]
    if n_extra:
        blocks.append(("extra", StandardScaler(), slice(n_base, n_base + n_extra)))
    return Pipeline([("pre", ColumnTransformer(blocks)), ("clf", LogisticRegression(max_iter=5000))])


def _fit(x: np.ndarray, y: np.ndarray, groups: np.ndarray, n_base: int, n_extra: int, pca: int | None, inner_splits: int):
    cv = StratifiedGroupKFold(inner_splits, shuffle=True, random_state=0)
    return GridSearchCV(_estimator(n_base, n_extra, pca), {"clf__C": META_C}, scoring="f1_weighted", cv=cv, n_jobs=-1
                        ).fit(x, y, groups=groups)


def meta_cv(table: pd.DataFrame, models: Sequence[str], fold_of: pd.Series, y_of: pd.Series, group_of: pd.Series,
            extra: pd.DataFrame | None = None, train_ids: set | None = None, nested: bool = True, gate: bool = False,
            pca: int | None = None, inner_splits: int = 3) -> dict:
    """Outer-fold meta-classification. Returns OOF meta probabilities (by id) and per-fold details.

    ``extra``: per-id fixed features (e.g. structural), joined by id. ``train_ids``: ids allowed as meta-training rows
    (e.g. the clean pool; overexposed copies are eval-only). ``gate``: M05d confidence gate between a base-only and a
    base+extra meta-classifier, tau chosen on inner OOF of the meta-training rows.
    """
    if gate and extra is None:
        raise ValueError("gate needs extra features")
    out, info = [], []
    for k in sorted(fold_of[fold_of.index.isin(table["id"])].unique()):
        tr, ev = assemble(table, models, int(k), fold_of, nested)
        if train_ids is not None:
            tr = tr[tr.index.isin(train_ids)]
        n_base = tr.shape[1]
        if extra is not None:
            tr, ev = tr.join(extra, how="inner"), ev.join(extra, how="inner")
        n_extra = tr.shape[1] - n_base
        x_tr, x_ev = tr.to_numpy(float), ev.to_numpy(float)
        y_tr, g_tr = y_of[tr.index].to_numpy(), group_of[tr.index].to_numpy()
        row = dict(fold=int(k), n_train=len(tr), n_eval=len(ev))
        if gate:
            base_cols = slice(0, n_base)
            m_base = _fit(x_tr[:, base_cols], y_tr, g_tr, n_base, 0, pca, inner_splits)
            m_full = _fit(x_tr, y_tr, g_tr, n_base, n_extra, pca, inner_splits)
            cv = StratifiedGroupKFold(inner_splits, shuffle=True, random_state=0)
            p_b = cross_val_predict(m_base.best_estimator_, x_tr[:, base_cols], y_tr, groups=g_tr, cv=cv, method="predict_proba")
            p_f = cross_val_predict(m_full.best_estimator_, x_tr, y_tr, groups=g_tr, cv=cv, method="predict_proba")
            conf = p_b.max(1)
            taus = np.quantile(conf, GATE_QUANTILES)
            scores = [f1_score(y_tr, np.where(conf >= t, p_b.argmax(1), p_f.argmax(1)), average="weighted") for t in taus]
            tau = float(taus[int(np.argmax(scores))])
            pb, pf = m_base.predict_proba(x_ev[:, base_cols]), m_full.predict_proba(x_ev)
            proba = np.where((pb.max(1) >= tau)[:, None], pb, pf)
            row |= dict(tau=tau, frac_gated_to_fused=float((pb.max(1) < tau).mean()))
        else:
            m = _fit(x_tr, y_tr, g_tr, n_base, n_extra, pca, inner_splits)
            proba = m.predict_proba(x_ev)
            row |= dict(C=m.best_params_["clf__C"])
        info.append(row)
        out.append(pd.DataFrame(proba, index=ev.index, columns=range(NUM_CLASSES)))
    return dict(proba=pd.concat(out).sort_index(), folds=pd.DataFrame(info), nested=nested)


# ---------------------------------------------------------------- statistics
def group_bootstrap(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, groups: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """WF1(b) - WF1(a) with a paired bootstrap that resamples whole groups (near-duplicates move together)."""
    rng = np.random.default_rng(seed)
    labels = list(range(NUM_CLASSES))
    wf1 = lambda yy, pp: f1_score(yy, pp, labels=labels, average="weighted", zero_division=0)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    d = np.empty(n)
    for i in range(n):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        d[i] = wf1(y[idx], pred_b[idx]) - wf1(y[idx], pred_a[idx])
    return dict(delta=float(wf1(y, pred_b) - wf1(y, pred_a)), ci_low=float(np.quantile(d, 0.025)), ci_high=float(np.quantile(d, 0.975)))


def targets_met(per_fold_delta: pd.Series, boot: dict) -> dict:
    """Pre-registered research targets: mean per-fold delta >= 0.005, >= 4/5 folds improved, CI lower bound > 0."""
    res = dict(mean_delta=float(per_fold_delta.mean()), folds_improved=int((per_fold_delta > 0).sum()), ci_low=boot["ci_low"])
    res["met"] = res["mean_delta"] >= 0.005 and res["folds_improved"] >= 4 and res["ci_low"] > 0
    return res
