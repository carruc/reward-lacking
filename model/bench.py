"""Throughput / memory benchmarks for capacity planning.

    python -m model.bench compute   # training-step img/s and peak memory per backbone (synthetic batches, random weights)
    python -m model.bench data      # data-pipeline img/s (real images, augmentation, morphology feature modes)

Results go to ``artifacts/bench/*.json``. Compute does not depend on weight values, so pretrained=False avoids downloads.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

from data.audit import ARTIFACTS_DIR
from model.device import select_device
from model.nets import Classifier, create_backbone, param_groups

CANDIDATES = [  # (timm checkpoint used for real training, input size, batch size)
    ("convnext_tiny.fb_in22k_ft_in1k", 256, 32),
    ("convnext_small.fb_in22k_ft_in1k", 256, 32),
    ("convnext_base.fb_in22k_ft_in1k", 256, 32),
    ("convnextv2_tiny.fcmae_ft_in22k_in1k", 256, 32),
    ("convnextv2_base.fcmae_ft_in22k_in1k", 256, 32),
    ("tf_efficientnetv2_s.in21k_ft_in1k", 256, 32),
    ("swinv2_base_window12to16_192to256.ms_in22k_ft_in1k", 256, 32),
    ("vit_base_patch14_reg4_dinov2.lvd142m", 252, 32),
    ("eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", 252, 32),
    ("convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320", 256, 16),
    ("vit_large_patch14_reg4_dinov2.lvd142m", 252, 16),
]


def _sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def _mem(dev) -> float:
    if dev.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    return float("nan")


def compute(models=CANDIDATES, steps: int = 8, warmup: int = 3) -> list[dict]:
    dev = select_device()
    out = []
    for name, size, bs in models:
        if dev.type == "mps":
            torch.mps.empty_cache()
        if dev.type == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            m = Classifier(create_backbone(name, pretrained=False, img_size=size), n_aux=35).to(dev).to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(param_groups(m, 0.05, 0.8), lr=1e-4)
            x = torch.randn(bs, 3, size, size, device=dev).contiguous(memory_format=torch.channels_last)
            a, y = torch.randn(bs, 35, device=dev), torch.randint(0, 10, (bs,), device=dev)
            dt = torch.bfloat16 if dev.type != "cpu" else None
            for i in range(warmup + steps):
                if i == warmup:
                    _sync(dev); t0 = time.time()
                with torch.autocast(dev.type, dtype=dt, enabled=dt is not None):
                    loss = torch.nn.functional.cross_entropy(m(x, a).float(), y)
                loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            _sync(dev)
            sec = (time.time() - t0) / steps
            m.eval()
            with torch.no_grad(), torch.autocast(dev.type, dtype=dt, enabled=dt is not None):
                _sync(dev); t1 = time.time()
                for _ in range(steps):
                    m(x, a)
                _sync(dev)
            inf = bs * steps / (time.time() - t1)
            row = dict(model=name, img_size=size, batch=bs, params_m=sum(p.numel() for p in m.parameters()) / 1e6,
                       train_img_s=bs / sec, infer_img_s=inf, mem_gb=_mem(dev), device=str(dev))
        except Exception as e:  # OOM etc.: record and continue
            row = dict(model=name, img_size=size, batch=bs, error=f"{type(e).__name__}: {str(e)[:160]}", device=str(dev))
        print(json.dumps(row), flush=True)
        out.append(row)
        del m
    return out


def data(n_batches: int = 60, batch: int = 32, workers: int = 8) -> list[dict]:
    import pandas as pd
    import timm
    from torch.utils.data import DataLoader

    from data.audit import DATASET_DIR
    from data.folds import load
    from model.augment import make_config
    from model.fit import EpochSampler, GalaxyDataset, aux_table

    rows = load().query("role == 'train'").head(batch * n_batches)
    dcfg = timm.data.resolve_data_config({}, model=timm.create_model("convnext_tiny", pretrained=False))
    aux = aux_table("morph")
    out = []
    for prof, mode, kind in [("geom", "", ""), ("robust", "", ""), ("robust", "cached", "morph"), ("robust", "hybrid", "morph"),
                             ("robust", "online", "morph")]:
        ds = GalaxyDataset(rows, DATASET_DIR / "train", 256, dcfg["mean"], dcfg["std"], make_config(prof),
                           aux if kind else None, kind, mode or "cached", 0)
        sampler = EpochSampler(torch.utils.data.SequentialSampler(ds), len(ds))
        dl = DataLoader(ds, batch, sampler=sampler, num_workers=workers)
        t0 = time.time()
        n = sum(len(b[0]) for b in dl)
        row = dict(aug=prof, aux_mode=mode or "none", workers=workers, img_s=n / (time.time() - t0))
        print(json.dumps(row), flush=True)
        out.append(row)
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "compute"
    res = compute() if what == "compute" else data()
    path = ARTIFACTS_DIR / "bench" / f"{what}_{select_device().type}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2) + "\n")
