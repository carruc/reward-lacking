"""Frozen, group-aware validation folds for our independent pipeline (``splits/folds_v1.csv`` + manifest).

Every train id gets a role:
- ``train``               clean pool: trained on and validated on (fold 0-4).
- ``overexposed_copy``    verified overexposed label-swapped duplicate; carries its matched original's group and fold, so the
                          pair never straddles train/validation. Its raw label is wrong; using it with the original's label is an
                          inferred label correction (permission-gated, off by default).
- ``alien``               manually annotated alien overlay; excluded (fold -1).
- ``alien_candidate``     unannotated detector positive (visually alien, unconfirmed); kept separate, excluded from training and
                          from the headline validation metric by default; given a fold so it can be evaluated separately.
- ``blank``               constant frame; excluded (fold -1).

Groups: border-ring near-duplicates (> 0.90, union-find, as ``data.cleaning``) over the pool and candidates; copies join their
original's group. Folds: StratifiedGroupKFold(5, shuffle, seed 42) on pool + candidates — identical to the provisional folds of
Phases 02-03; candidates are then separated by role.
Labels are not stored in the split file (they stay in ``train.csv``).
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from data.audit import ARTIFACTS_DIR, AUDIT_DIR, DATASET_DIR, REPO_ROOT, compute_features
from eval.label_noise import duplicate_groups, group_folds

SPLITS_DIR = REPO_ROOT / "splits"
VERSION = "v1"
SEED = 42
N_SPLITS = 5
ANNOTATIONS = ARTIFACTS_DIR / "annotations" / "train_extra_labels_2026-11-26.csv"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(out_dir: Path = SPLITS_DIR) -> pd.DataFrame:
    """Build and write ``folds_v1.csv`` + ``folds_v1.json`` from the Phase 01 audit outputs."""
    data = compute_features()
    feats = data["features"]
    flags = pd.read_csv(AUDIT_DIR / "artifact_flags.csv", keep_default_na=False)
    assert (flags.id.to_numpy() == feats.id.to_numpy()).all()
    tr = (feats.split == "train").to_numpy()
    ids = feats.id.to_numpy()
    cand = set(pd.read_csv(AUDIT_DIR / "alien_candidates.csv")["id"])
    ov = pd.read_csv(AUDIT_DIR / "overexposed_matches.csv").query("verified")

    role = np.full(len(feats), "", dtype=object)
    role[tr] = "train"
    role[tr & flags.alien_annotated.to_numpy()] = "alien"
    role[tr & flags.blank_flag.to_numpy()] = "blank"
    role[np.isin(ids, ov.id)] = "overexposed_copy"
    role[np.isin(ids, list(cand)) & (role == "train")] = "alien_candidate"

    pool = role == "train"
    grouped = pool | (role == "alien_candidate")
    gidx = np.where(grouped)[0]
    raw_groups = duplicate_groups(data["ring"][gidx])
    group = pd.Series(-1, index=ids)
    group.iloc[gidx] = raw_groups
    # Folds are assigned on pool + candidates (the 3,004-image set of Phases 02-03, same call and seed), so they are identical
    # to the provisional folds; candidates are then kept separate through their role, not by changing the split.
    fold = pd.Series(-1, index=ids)
    fold.iloc[gidx] = group_folds(feats.label.to_numpy()[gidx].astype(int), raw_groups, N_SPLITS, SEED)
    matched = pd.Series("", index=ids)
    for cid, mid in zip(ov.id, ov.matched_id, strict=True):
        group[cid], fold[cid], matched[cid] = group[mid], fold[mid], mid

    out = pd.DataFrame({"id": ids, "role": role, "group": group.to_numpy(), "fold": fold.to_numpy(), "matched_id": matched.to_numpy()})[tr]
    out["group"] = np.where(out.group >= 0, "g" + out.group.astype(str), "")
    out.loc[out.role.isin(["alien", "blank"]), "fold"] = -1
    check(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / f"folds_{VERSION}.csv"
    out.to_csv(csv, index=False, lineterminator="\n")
    labels = pd.read_csv(DATASET_DIR / "train.csv").set_index("id")["label"]
    pool_df = out[out.role == "train"]
    manifest = dict(
        version=VERSION, created=str(date.today()), seed=SEED, n_splits=N_SPLITS,
        method="StratifiedGroupKFold(shuffle=True) on roles train + alien_candidate (identical to the Phase 02-03 provisional folds); groups = union-find of border-ring similarity > 0.90 "
               "(data.cleaning vector); overexposed copies inherit their matched original's group and fold",
        roles=out.role.value_counts().to_dict(),
        pool_fold_sizes=pool_df.fold.value_counts().sort_index().to_dict(),
        pool_fold_class_counts={int(k): labels[g.id].value_counts().sort_index().to_dict() for k, g in pool_df.groupby("fold")},
        multi_member_groups=int((pool_df.group.value_counts() > 1).sum()),
        alien_candidate_policy="excluded from training and from the headline clean-validation metric by default; evaluated separately",
        overexposed_copy_policy="never trained on with raw labels; corrected-label use is an inferred label correction, off by default "
                                "and conditional on organizer permission",
        sha256={"folds_csv": _sha(csv), "train_csv": _sha(DATASET_DIR / "train.csv"), "annotations": _sha(ANNOTATIONS)},
    )
    (out_dir / f"folds_{VERSION}.json").write_text(json.dumps(manifest, indent=2, default=int) + "\n")
    return out


def check(df: pd.DataFrame) -> None:
    """Invariants: no group spans two folds; every copy shares its original's fold; excluded roles have fold -1."""
    grouped = df[(df.group != "") & (df.fold >= 0)]
    spans = grouped.groupby("group").fold.nunique()
    if (spans > 1).any():
        raise AssertionError(f"groups spanning folds: {spans[spans > 1].index[:5].tolist()}")
    fold_of = df.set_index("id").fold
    cp = df[df.role == "overexposed_copy"]
    if not (cp.fold.to_numpy() == fold_of[cp.matched_id].to_numpy()).all():
        raise AssertionError("an overexposed copy is in a different fold than its original")
    if (df[df.role.isin(["alien", "blank"])].fold != -1).any():
        raise AssertionError("excluded roles must have fold -1")


def load(version: str = VERSION, splits_dir: Path = SPLITS_DIR, data_dir: Path = DATASET_DIR, verify: bool = True) -> pd.DataFrame:
    """Load the frozen folds, verifying the split file and ``train.csv`` against the manifest hashes."""
    csv, man = splits_dir / f"folds_{version}.csv", json.loads((splits_dir / f"folds_{version}.json").read_text())
    if verify:
        if _sha(csv) != man["sha256"]["folds_csv"]:
            raise ValueError(f"{csv.name} does not match its manifest hash")
        if _sha(data_dir / "train.csv") != man["sha256"]["train_csv"]:
            raise ValueError("train.csv differs from the one the folds were built on")
    df = pd.read_csv(csv, keep_default_na=False)
    df["fold"] = df["fold"].astype(int)
    check(df)
    return df.merge(pd.read_csv(data_dir / "train.csv"), on="id", how="left")


if __name__ == "__main__":
    d = build()
    print(d.role.value_counts().to_dict())
