"""Leakage-free clean CV splits and fold-aligned overexposed dataset splits."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data.cleaning import (
    DEFAULT_CLEAN_FOLDS,
    DEFAULT_DROPPED_CSV,
    DEFAULT_SUMMARY_JSON,
    DEFAULT_TRAIN_CSV,
    DEFAULT_TRAIN_DIR,
    build_clean_folds,
)
from model.overnight import DATA_ROOT, write_csv_atomic

DEFAULT_OVEREXPOSED_FOLDS = DATA_ROOT / "overexposed_folds.csv"


_OV_REQUIRED_COLS = (
    "id",
    "raw_label",
    "true_label",
    "matched_id",
    "matched_fold",
    "sky_med",
    "std_gray",
    "border_sim",
)


def _load_and_validate_clean_df(clean_folds_path: Path) -> pd.DataFrame:
    clean_df = pd.read_csv(clean_folds_path)
    if len(clean_df) != 3004:
        raise AssertionError(f"Expected 3,004 rows in {clean_folds_path}, found {len(clean_df)}.")
    if clean_df[["id", "label", "fold"]].isna().any().any():
        raise AssertionError(f"Found NaNs in required columns of {clean_folds_path}.")
    clean_df["id"] = clean_df["id"].astype(str)
    clean_df["label"] = clean_df["label"].astype(int)
    clean_df["fold"] = clean_df["fold"].astype(int)
    if set(clean_df["fold"].unique()) != {0, 1, 2, 3, 4}:
        raise AssertionError(f"Expected folds 0..4 in {clean_folds_path}, got {sorted(clean_df['fold'].unique())}.")
    return clean_df


def _validate_overexposed_df(ov_df: pd.DataFrame, clean_df: pd.DataFrame) -> pd.DataFrame:
    missing_cols = [c for c in _OV_REQUIRED_COLS if c not in ov_df.columns]
    if missing_cols:
        raise AssertionError(f"Missing required columns in overexposed_folds: {missing_cols}")
    if len(ov_df) != 996:
        raise AssertionError(f"Expected 996 rows in overexposed_folds, got {len(ov_df)}.")
    if ov_df[list(_OV_REQUIRED_COLS)].isna().any().any():
        raise AssertionError("Found NaNs in required columns of overexposed_folds.")

    ov_df = ov_df.copy()
    ov_df["id"] = ov_df["id"].astype(str)
    ov_df["matched_id"] = ov_df["matched_id"].astype(str)
    for col in ("raw_label", "true_label", "matched_fold"):
        ov_df[col] = pd.to_numeric(ov_df[col], errors="raise").astype(int)
    for col in ("sky_med", "std_gray", "border_sim"):
        ov_df[col] = pd.to_numeric(ov_df[col], errors="raise").astype(float)

    clean_ids = set(clean_df["id"])
    if not set(ov_df["id"]).isdisjoint(clean_ids):
        raise AssertionError("Overexposed IDs overlap with clean_folds.csv.")
    if set(ov_df["matched_fold"].unique()) != {0, 1, 2, 3, 4}:
        raise AssertionError(f"Expected matched_fold in 0..4, got {sorted(ov_df['matched_fold'].unique())}.")

    fold_map = clean_df.set_index("id")["fold"].to_dict()
    mapped = ov_df["matched_id"].map(fold_map)
    if mapped.isna().any():
        n_missing = int(mapped.isna().sum())
        raise AssertionError(f"Found {n_missing} overexposed rows without a matched fold in clean_folds.csv.")
    if not (ov_df["matched_fold"] == mapped.astype(int)).all():
        raise AssertionError("overexposed_folds matched_fold values do not match clean_folds.csv.")
    return ov_df.reset_index(drop=True)


def ensure_splits(
    clean_folds_path: Path = DEFAULT_CLEAN_FOLDS,
    dropped_csv_path: Path = DEFAULT_DROPPED_CSV,
    overexposed_folds_path: Path = DEFAULT_OVEREXPOSED_FOLDS,
    train_csv_path: Path = DEFAULT_TRAIN_CSV,
    train_dir: Path = DEFAULT_TRAIN_DIR,
    summary_json_path: Path = DEFAULT_SUMMARY_JSON,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify immutable clean 5-fold splits and fold-aligned ``overexposed_folds.csv``."""
    if clean_folds_path.exists() and overexposed_folds_path.exists():
        clean_df = _load_and_validate_clean_df(clean_folds_path)
        ov_df = _validate_overexposed_df(pd.read_csv(overexposed_folds_path), clean_df)
        return clean_df, ov_df

    if not clean_folds_path.exists():
        build_clean_folds(
            train_csv=train_csv_path,
            train_dir=train_dir,
            clean_folds_path=clean_folds_path,
            dropped_csv_path=dropped_csv_path,
            summary_json_path=summary_json_path,
        )
    elif not dropped_csv_path.exists():
        raise FileNotFoundError(
            f"Refusing to regenerate existing {clean_folds_path} because "
            f"{overexposed_folds_path} and {dropped_csv_path} are both missing."
        )

    clean_df = _load_and_validate_clean_df(clean_folds_path)
    dropped_df = pd.read_csv(dropped_csv_path, keep_default_na=False)

    clean_ids = set(clean_df["id"])
    dropped_ids = set(dropped_df["id"].astype(str))
    overlap = clean_ids & dropped_ids
    if overlap:
        raise AssertionError(f"Found {len(overlap)} overlapping IDs between clean and dropped splits.")

    ov_raw = dropped_df[dropped_df["drop_reason"] == "overexposed_duplicate"].copy()
    if len(ov_raw) != 996:
        raise AssertionError(f"Expected 996 overexposed_duplicate rows, found {len(ov_raw)}.")

    fold_map = clean_df.set_index("id")["fold"].to_dict()
    matched_folds = ov_raw["matched_id"].astype(str).map(fold_map)
    if matched_folds.isna().any():
        n_missing = int(matched_folds.isna().sum())
        raise AssertionError(f"Found {n_missing} overexposed rows without a matched fold in clean_folds.csv.")

    ov_df = _validate_overexposed_df(
        pd.DataFrame(
            {
                "id": ov_raw["id"].astype(str),
                "raw_label": ov_raw["label"],
                "true_label": ov_raw["matched_label"],
                "matched_id": ov_raw["matched_id"].astype(str),
                "matched_fold": matched_folds,
                "sky_med": ov_raw["sky_med"],
                "std_gray": ov_raw["std_gray"],
                "border_sim": ov_raw["border_sim"],
            }
        ),
        clean_df,
    )
    write_csv_atomic(ov_df, overexposed_folds_path)
    return clean_df, ov_df
