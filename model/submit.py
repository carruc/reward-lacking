"""Fixed-model test inference and submission writing.

    python -m model.submit predict --runs a01_convnext_tiny [--folds 0 1 2 3 4]   # -> <run>/test_probs.csv
    python -m model.submit write --probs a01_convnext_tiny --out artifacts/submissions/a01.csv
    python -m model.submit write --probs ensemble_x/test_probs.csv --out ...

Test images are only read for inference with frozen weights (8-view D4 TTA; no parameter updates, no adaptation, no
pseudo-labels). Morphology features for test images are extracted deterministically; their normalisation statistics are the
training-fold buffers stored in each checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.audit import ARTIFACTS_DIR, DATASET_DIR
from model.device import select_device
from model.fit import NUM_CLASSES, RUNS_DIR, GalaxyDataset, RunConfig, amp_dtype, aux_table, predict
from model.nets import Classifier, create_backbone

PCOLS = [f"p{c}" for c in range(NUM_CLASSES)]


def predict_fold(run_dir: Path, ids: pd.DataFrame, split: str = "test", tta: str = "d4", workers: int = 8) -> np.ndarray:
    import timm

    ck = torch.load(run_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    cfg = RunConfig(**ck["config"])
    device = select_device()
    backbone = create_backbone(cfg.model, pretrained=False, drop_path=0.0, img_size=cfg.img_size)
    aux = aux_table(cfg.aux_features, split) if cfg.aux_features else None
    model = Classifier(backbone, n_aux=0 if aux is None else aux.shape[1], aux_hidden=cfg.aux_hidden,
                       aux_dropout=cfg.aux_dropout, head_dropout=cfg.head_dropout)
    model.load_state_dict(ck["model"])
    model.to(device)
    dcfg = timm.data.resolve_data_config({}, model=backbone)
    n_views = 8 if tta == "d4" else 1
    ds = GalaxyDataset(ids.assign(label=0), DATASET_DIR / split, cfg.img_size, dcfg["mean"], dcfg["std"], None, aux,
                       cfg.aux_features, cfg.aux_mode, cfg.seed, -2 if n_views > 1 else -1)
    dl = DataLoader(ds, cfg.batch_size * 2, sampler=range(n_views * len(ds)), num_workers=workers)
    return predict(model, dl, device, amp_dtype(cfg, device)).reshape(n_views, len(ds), NUM_CLASSES).mean(0)


def predict_runs(name: str, folds: list[int], runs_dir: Path = RUNS_DIR, tta: str = "d4", workers: int = 8) -> pd.DataFrame:
    """Equal-weight average of the fold models' test probabilities -> ``<run>/test_probs.csv``."""
    ids = pd.read_csv(DATASET_DIR / "sample_submission.csv")[["id"]]
    probs = np.mean([predict_fold(runs_dir / name / f"fold{k}", ids, "test", tta, workers) for k in folds], axis=0)
    out = ids.copy()
    out[PCOLS] = probs
    out.to_csv(runs_dir / name / "test_probs.csv", index=False)
    return out


def write_submission(probs: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Validate and write the official ``id,label`` CSV (integer labels 0-9, ids in sample_submission order)."""
    sample = pd.read_csv(DATASET_DIR / "sample_submission.csv")
    probs = probs.set_index("id").loc[sample["id"]]  # raises if any id is missing
    sub = pd.DataFrame({"id": sample["id"].to_numpy(), "label": probs[PCOLS].to_numpy().argmax(1).astype(int)})
    assert list(sub.columns) == ["id", "label"] and len(sub) == len(sample) and sub.id.is_unique
    assert sub.label.between(0, NUM_CLASSES - 1).all() and sub.label.dtype.kind == "i"
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False, lineterminator="\n")
    return sub


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--tta", default="d4")
    p.add_argument("--workers", type=int, default=8)
    w = sub.add_parser("write")
    w.add_argument("--probs", required=True, help="run name (uses <run>/test_probs.csv) or a CSV path")
    w.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "predict":
        for r in a.runs:
            predict_runs(r, a.folds, tta=a.tta, workers=a.workers)
            print("wrote", RUNS_DIR / r / "test_probs.csv")
    else:
        path = Path(a.probs) if a.probs.endswith(".csv") else RUNS_DIR / a.probs / "test_probs.csv"
        s = write_submission(pd.read_csv(path), Path(a.out))
        print(f"wrote {a.out}: {len(s)} rows; label counts {s.label.value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
