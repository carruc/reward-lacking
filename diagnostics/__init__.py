"""Internal and external Deep Learning diagnostics package for SPAGHETTI-1 / Galaxy10."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_ROOT = REPO_ROOT / "artifacts"
DIAG_ROOT = ARTIFACTS_ROOT / "diagnostics"
CATALOG_PATH = DIAG_ROOT / "catalog.json"
PROBES_DIR = DIAG_ROOT / "probes"
FIGURES_DIR = DIAG_ROOT / "figures"
LEDGER_PATH = DIAG_ROOT / "leaderboard.json"

NUM_CLASSES = 10
CLASS_NAMES: tuple[str, ...] = (
    "Disturbed",
    "Merging",
    "Round Smooth",
    "In-between Round Smooth",
    "Cigar Smooth",
    "Barred Spiral",
    "Unbarred Tight Spiral",
    "Unbarred Loose Spiral",
    "Edge-on no Bulge",
    "Edge-on with Bulge",
)
CLASS_SHORT_NAMES: tuple[str, ...] = (
    "C0 Disturbed",
    "C1 Merging",
    "C2 Round",
    "C3 In-between",
    "C4 Cigar",
    "C5 Barred",
    "C6 Tight",
    "C7 Loose",
    "C8 Edge NoB",
    "C9 Edge B",
)
CLASS_COLORS: tuple[str, ...] = (
    "#4f9cf9",
    "#f472b6",
    "#34d399",
    "#fbbf24",
    "#a78bfa",
    "#fb7185",
    "#22d3ee",
    "#a3e635",
    "#f97316",
    "#60a5fa",
)

_JSONL_LOCK = threading.Lock()


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy/path/non-finite objects into strict JSON-safe primitives."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_json(v) for v in obj]
    return str(obj)


def write_text_atomic(text: str, path: Path) -> None:
    """Atomically write UTF-8 text to ``path`` using a temporary sibling file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_json_atomic(payload: Any, path: Path, compact: bool = False) -> None:
    """Atomically write strict JSON (no NaN/Infinity) to ``path``."""
    cleaned = sanitize_json(payload)
    if compact:
        encoded = json.dumps(cleaned, separators=(",", ":"), allow_nan=False)
    else:
        encoded = json.dumps(cleaned, indent=2, allow_nan=False) + "\n"
    write_text_atomic(encoded, path)


def append_jsonl(record: dict[str, Any], path: Path) -> None:
    """Thread-safely append one sanitized strict-JSON line to ``path``."""
    path = Path(path)
    cleaned = sanitize_json(record)
    line = json.dumps(cleaned, separators=(",", ":"), allow_nan=False) + "\n"
    with _JSONL_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL telemetry file, skipping empty or malformed trailing lines."""
    path = Path(path)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records
