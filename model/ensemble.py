"""Leakage-safe ensembling of 5-fold experiments from their OOF predictions.

    python -m model.ensemble --runs a01_convnext_tiny b02_convnext_base ... --name ens_v1

Each run must have ``fold0..4/oof.csv`` (validation predictions of a model that never trained on them) and, for submission,
``test_probs.csv``. Weights come from greedy forward selection with replacement (Caruana et al., 2004) on OOF weighted F1.
The reported estimate is **nested**: for each outer fold, selection uses only the other four folds' OOF rows and is scored on the
held-out fold, so the selection step itself never sees the rows it is evaluated on. Final weights are then fitted on all OOF rows.
Public leaderboard feedback is never used.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from model.fit import NUM_CLASSES, RUNS_DIR

PCOLS = [f"p{c}" for c in range(NUM_CLASSES)]


def load_oof(name: str) -> pd.DataFrame:
    parts = [pd.read_csv(RUNS_DIR / name / f"fold{k}" / "oof.csv") for k in range(5)]
    return pd.concat(parts).set_index("id").sort_index()


def wf1(y: np.ndarray, p: np.ndarray) -> float:
    return f1_score(y, p.argmax(1), average="weighted")


def greedy(probs: list[np.ndarray], y: np.ndarray, rounds: int = 25) -> np.ndarray:
    """Forward selection with replacement; returns non-negative weights summing to 1."""
    counts = np.zeros(len(probs))
    current = np.zeros_like(probs[0])
    for _ in range(rounds):
        scores = [wf1(y, (current * counts.sum() + p) / (counts.sum() + 1)) for p in probs]
        j = int(np.argmax(scores))
        counts[j] += 1
        current = sum(c * p for c, p in zip(counts, probs)) / counts.sum()
    return counts / counts.sum()


def evaluate(names: list[str]) -> dict:
    oofs = [load_oof(n) for n in names]
    ids = oofs[0].index
    for o in oofs[1:]:
        if not o.index.equals(ids):
            raise ValueError("runs do not share the same OOF ids (different folds or pools)")
    y, fold = oofs[0]["label"].to_numpy(), oofs[0]["fold"].to_numpy()
    probs = [o[PCOLS].to_numpy() for o in oofs]
    single = {n: wf1(y, p) for n, p in zip(names, probs)}
    equal = wf1(y, np.mean(probs, 0))
    nested_pred = np.zeros_like(probs[0])
    for k in np.unique(fold):
        tr, va = fold != k, fold == k
        w = greedy([p[tr] for p in probs], y[tr])
        nested_pred[va] = sum(wi * p[va] for wi, p in zip(w, probs))
    weights = greedy(probs, y)
    return dict(runs=names, single_oof_wf1=single, equal_weight_oof_wf1=equal, greedy_nested_oof_wf1=wf1(y, nested_pred),
                greedy_weights_all_oof=dict(zip(names, map(float, weights))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--weights", choices=["greedy", "equal"], default="greedy")
    a = ap.parse_args()
    res = evaluate(a.runs)
    out = RUNS_DIR / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "ensemble.json").write_text(json.dumps(res, indent=2) + "\n")
    w = res["greedy_weights_all_oof"] if a.weights == "greedy" else {n: 1 / len(a.runs) for n in a.runs}
    tests = [(n, pd.read_csv(RUNS_DIR / n / "test_probs.csv").set_index("id")) for n in a.runs if (RUNS_DIR / n / "test_probs.csv").exists()]
    if len(tests) == len(a.runs):
        p = sum(w[n] * t[PCOLS] for n, t in tests)
        p.reset_index().to_csv(out / "test_probs.csv", index=False)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
