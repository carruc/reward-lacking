"""Overnight multi-backbone, LLRD, 8x-TTA, hedging, and ensembling pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "artifacts" / "dataset"
OUT_ROOT = REPO_ROOT / "artifacts" / "overnight_281126"
CKPT_ROOT = REPO_ROOT / "artifacts" / "checkpoints" / "overnight_281126"
SUB_ROOT = REPO_ROOT / "artifacts" / "submissions"
HF_CACHE = REPO_ROOT / "artifacts" / "hf_cache"
NUM_CLASSES = 10


def write_text_atomic(text: str, path: Path) -> None:
    """Atomically write UTF-8 text to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_json_atomic(payload: dict, path: Path) -> None:
    """Atomically write pretty-formatted JSON to ``path``."""
    write_text_atomic(json.dumps(payload, indent=2) + "\n", path)


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    """Atomically write a DataFrame CSV with Unix line endings to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(path)
