"""Training engine for our independent pipeline (A01 RGB / A02 RGB + morphology), MPS / CUDA / CPU.

Usage:
    python -m model.fit --config configs/a01_convnext_tiny.json --fold 0 [--set key=value ...]
    python -m model.fit --config ... --fold 0 --smoke            # tiny run for readiness checks

Outputs per run: ``<out_root>/<name>/fold<k>/`` with config.json, history.csv, checkpoint_last.pt (resumable), checkpoint_best.pt,
metrics.json, oof.csv (id, label, p0..p9; 8-view D4 TTA), confusion.csv, curves.png. Uses only the frozen folds in ``splits/``,
competition images, and general-purpose pretrained weights. Test images are never read here.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler, WeightedRandomSampler

from data.audit import ARTIFACTS_DIR, DATASET_DIR
from data.folds import load as load_folds
from eval.metrics import compute_classification_metrics
from model.augment import AugConfig, augment, make_config
from model.bench import _mem
from model.device import select_device
from model.nets import NUM_CLASSES, Classifier, create_backbone, param_groups

RUNS_DIR = ARTIFACTS_DIR / "runs"
# Corruption-robustness probes on the clean validation fold: one generic operation at a time, fixed seed (identical images for
# every config). Same operation families as the "robust" training profile, so this measures robustness to train-observed
# corruption types, not to unseen ones. Test prevalence (Phase 01 audit): blur 9.3 %, overexposed 2.5 %, local colour 1.5 %.
CORRUPTIONS = {"blur": dict(p_blur=1.0), "exposure": dict(p_exposure=1.0), "noise": dict(p_noise=1.0),
               "stripe": dict(p_stripe=1.0), "patch": dict(p_patch=1.0)}
CORRUPTION_SEED = 20261201


@dataclass
class RunConfig:
    name: str = "a01_convnext_tiny"
    model: str = "convnext_tiny.fb_in22k_ft_in1k"
    pretrained: bool = True
    img_size: int = 256
    drop_path: float = 0.1
    head_dropout: float = 0.2
    # A02 morphology / polar branch
    aux_features: str = ""             # "" (A01) | "morph" | "polar" | "morph+polar"
    aux_mode: str = "hybrid"           # "cached" | "hybrid" | "online"
    aux_hidden: int = 64
    aux_dropout: float = 0.2
    alpha_init: float = 0.1
    # optimisation
    epochs: int = 20
    warmup_epochs: float = 1.0
    lr: float = 2e-4
    min_lr_ratio: float = 0.01
    layer_decay: float = 0.8
    weight_decay: float = 0.05
    batch_size: int = 32
    grad_accum: int = 1
    clip_grad: float = 1.0
    amp: str = "auto"                  # "auto" | "bf16" | "fp16" | "none"
    ema_decay: float = 0.999           # 0 disables EMA
    patience: int = 6
    abort_rules: list = field(default_factory=list)   # [[epoch, min_val_wf1], ...] multi-fidelity early termination
    channels_last: bool = True
    grad_checkpointing: bool = False
    # loss / imbalance
    label_smoothing: float = 0.1
    class_weight: str = "none"         # "none" | "inv_sqrt" | "inv"
    focal_gamma: float = 0.0
    sampler: str = "none"              # "none" | "class_sqrt"
    # data
    folds_version: str = "v1"
    fold: int = 0
    include_overexposed_corrected: bool = False   # inferred label correction: requires organizer permission
    overexposed_weight: float = 0.5
    include_alien_candidates: bool = False
    aug_profile: str = "geom"
    aug: dict = field(default_factory=dict)       # overrides of AugConfig fields
    tta: str = "d4"                    # "d4" | "none" for the final OOF predictions
    # runtime
    seed: int = 42
    num_workers: int = 8
    out_root: str = ""
    limit_train: int = 0               # >0: subsample (smoke tests only)
    limit_val: int = 0

    @staticmethod
    def from_file(path: str | Path, overrides: dict | None = None) -> RunConfig:
        d = json.loads(Path(path).read_text()) | (overrides or {})
        known = {f.name for f in fields(RunConfig)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return RunConfig(**d)


# ---------------------------------------------------------------- data
def aux_columns(kind: str) -> list[str]:
    from data import morphology, polar

    cols = []
    if "morph" in kind:
        cols += [f"morph:{c}" for c in morphology.FEATURES]
    if "polar" in kind:
        cols += [f"polar:{c}" for c in polar.FEATURES]
    return cols


def aux_table(kind: str, split: str = "train") -> pd.DataFrame:
    """Cached features of ORIGINAL images of ``split``, indexed by id (deterministic extraction; nothing is fitted)."""
    from data import morphology, polar

    parts = []
    if "morph" in kind:
        m = morphology.compute_all()
        parts.append(m[m.split == split].set_index("id")[morphology.FEATURES].add_prefix("morph:"))
    if "polar" in kind:
        path = ARTIFACTS_DIR / "polar" / f"{split}_features.csv"
        if not path.exists():
            ids = pd.read_csv(DATASET_DIR / ("train.csv" if split == "train" else "sample_submission.csv"))[["id"]].assign(split=split)
            path.parent.mkdir(parents=True, exist_ok=True)
            polar.extract(ids).to_csv(path, index=False)
        parts.append(pd.read_csv(path).set_index("id")[polar.FEATURES].add_prefix("polar:"))
    return pd.concat(parts, axis=1)


def online_aux(img: np.ndarray, kind: str) -> np.ndarray:
    from data import morphology, polar

    out = []
    if "morph" in kind:
        f = morphology.image_morphology(img)
        out += [f[c] for c in morphology.FEATURES]
    if "polar" in kind:
        f = polar.polar_features(img)
        out += [f[c] for c in polar.FEATURES]
    return np.asarray(out, np.float32)


class EpochSampler(Sampler):
    """Wraps a sampler and adds ``epoch * n`` to every index, so persistent workers see the epoch (augmentation RNG)."""

    def __init__(self, base: Sampler, n: int):
        self.base, self.n, self.epoch = base, n, 0

    def __iter__(self):
        return (self.epoch * self.n + int(i) for i in self.base)

    def __len__(self) -> int:
        return len(self.base)


class GalaxyDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, root: Path, img_size: int, mean, std, aug: AugConfig | None,
                 aux: pd.DataFrame | None, aux_kind: str, aux_mode: str, seed: int, view: int = -1):
        self.ids, self.labels = rows["id"].tolist(), rows["label"].to_numpy(np.int64)
        self.weights = rows["weight"].to_numpy(np.float32) if "weight" in rows else np.ones(len(rows), np.float32)
        self.root, self.size, self.aug, self.seed, self.view = root, img_size, aug, seed, view
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        # torch tensors travel to spawned workers through shared memory; a large numpy payload in the pickled dataset makes
        # macOS spawn start workers one after another (pipe-buffer blocking): 13 s vs 2 s for 8 workers in our benchmark.
        self.aux = None if aux is None else torch.from_numpy(np.ascontiguousarray(aux.loc[self.ids].to_numpy(np.float32)))
        self.labels = torch.from_numpy(np.array(self.labels, dtype=np.int64))
        self.weights = torch.from_numpy(np.array(self.weights, dtype=np.float32))
        self.aux_kind, self.aux_mode = aux_kind, aux_mode

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, k: int):
        # the index encodes (epoch, i) for training and (TTA view, i) for evaluation datasets (view >= 0 ⇒ use it as given)
        epoch, i = divmod(int(k), len(self.ids))
        view = epoch if (self.aug is None and self.view == -2) else self.view
        with Image.open(self.root / f"{self.ids[i]}.png") as im:
            x = np.asarray(im.convert("RGB"), dtype=np.float32)
        photometric = False
        if self.aug is not None:
            rng = np.random.default_rng([self.seed, epoch, i])
            x, photometric = augment(x, self.aug, rng)
        if view >= 0:  # deterministic D4 view for TTA: k rotations, then optional flip
            x = np.rot90(x, view % 4)
            x = np.ascontiguousarray(x[:, ::-1] if view >= 4 else x)
        a = torch.zeros(0)
        if self.aux is not None:
            exact_cache = self.aug is None or not photometric
            if self.aux_mode == "online" or (self.aux_mode == "hybrid" and not exact_cache):
                a = torch.from_numpy(online_aux(x, self.aux_kind))
            else:  # rotation/reflection-invariant features: the cache is exact for D4 and approximate for arbitrary angles
                a = self.aux[i].clone()
        t = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1) / 255.0
        if self.size != t.shape[-1]:
            t = F.interpolate(t[None], size=(self.size, self.size), mode="bicubic", align_corners=False, antialias=True)[0].clamp(0, 1)
        return ((t - self.mean) / self.std).float(), a.float(), int(self.labels[i]), self.weights[i].clone()


def build_rows(cfg: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train rows, clean validation rows, alien-candidate validation rows) for ``cfg.fold``."""
    df = load_folds(cfg.folds_version)
    train_roles = ["train"] + (["alien_candidate"] if cfg.include_alien_candidates else [])
    tr = df[df.role.isin(train_roles) & (df.fold != cfg.fold)].assign(weight=1.0)
    if cfg.include_overexposed_corrected:  # inferred label correction (permission-gated): copy takes its original's label
        lab = df.set_index("id")["label"]
        cp = df[(df.role == "overexposed_copy") & (df.fold != cfg.fold)].copy()
        cp["label"] = lab[cp.matched_id].to_numpy()
        tr = pd.concat([tr, cp.assign(weight=cfg.overexposed_weight)])
    va = df[(df.role == "train") & (df.fold == cfg.fold)].assign(weight=1.0)
    cand = df[(df.role == "alien_candidate") & (df.fold == cfg.fold)].assign(weight=1.0)
    if cfg.limit_train:
        tr = tr.groupby("label").head(max(1, cfg.limit_train // NUM_CLASSES))
    if cfg.limit_val:
        va = va.groupby("label").head(max(1, cfg.limit_val // NUM_CLASSES))
    return tr.reset_index(drop=True), va.reset_index(drop=True), cand.reset_index(drop=True)


# ---------------------------------------------------------------- helpers
def provenance(backbone) -> dict:
    """Exact pretrained checkpoint and software versions, for the report."""
    import subprocess

    import timm

    pc = getattr(backbone, "pretrained_cfg", {}) or {}
    git = lambda *a: subprocess.check_output(["git", *a], cwd=Path(__file__).parent, text=True).strip()
    try:  # captured when training starts, so later edits to the tree do not relabel the run
        commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    except Exception:
        commit, dirty = "unknown", None
    from data.folds import SPLITS_DIR

    man = json.loads((SPLITS_DIR / "folds_v1.json").read_text())
    return dict(hf_hub_id=pc.get("hf_hub_id"), tag=pc.get("tag"), architecture=pc.get("architecture"), license=pc.get("license"),
                timm=timm.__version__, torch=torch.__version__, git_commit=commit, git_dirty=dirty,
                folds_sha256=man["sha256"]["folds_csv"])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def amp_dtype(cfg: RunConfig, device: torch.device) -> torch.dtype | None:
    if cfg.amp == "none" or device.type == "cpu":
        return None
    if cfg.amp == "fp16":
        return torch.float16
    if cfg.amp == "bf16":
        return torch.bfloat16
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.bfloat16


def lr_factor(step: int, total: int, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    p = (step - warmup) / max(total - warmup, 1)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


def class_weights(labels: np.ndarray, kind: str) -> torch.Tensor | None:
    if kind == "none":
        return None
    n = np.bincount(labels, minlength=NUM_CLASSES).astype(float)
    w = 1 / np.sqrt(n) if kind == "inv_sqrt" else 1 / n
    return torch.tensor(w / (w * n).sum() * n.sum(), dtype=torch.float32)


def loss_fn(logits, y, w_sample, cw, cfg: RunConfig):
    ce = F.cross_entropy(logits.float(), y, weight=cw, label_smoothing=cfg.label_smoothing, reduction="none")
    if cfg.focal_gamma > 0:
        pt = torch.softmax(logits.float(), 1).gather(1, y[:, None])[:, 0]
        ce = ce * (1 - pt).pow(cfg.focal_gamma)
    return (ce * w_sample).sum() / w_sample.sum()


@torch.no_grad()
def predict(model, loader, device, dtype) -> np.ndarray:
    model.eval()
    out = []
    for x, a, _, _ in loader:
        x = x.to(device, non_blocking=True)
        a = a.to(device) if a.numel() else None
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            out.append(torch.softmax(model(x, a).float(), 1).cpu().numpy())
    return np.concatenate(out)


def plot_curves(hist: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(hist.epoch, hist.train_loss, label="train loss"); ax[0].plot(hist.epoch, hist.val_loss, label="val loss"); ax[0].legend()
    ax[1].plot(hist.epoch, hist.val_wf1, label="val WF1"); ax[1].plot(hist.epoch, hist.val_macro_f1, label="val macro F1"); ax[1].legend()
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ---------------------------------------------------------------- main loop
def run(cfg: RunConfig, smoke: bool = False) -> dict:
    import timm
    from timm.utils import ModelEmaV3

    device = select_device()
    seed_everything(cfg.seed + cfg.fold)
    run_dir = Path(cfg.out_root or RUNS_DIR) / cfg.name / f"fold{cfg.fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "metrics.json").exists() and not smoke:
        return json.loads((run_dir / "metrics.json").read_text())
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")

    tr, va, cand = build_rows(cfg)
    aux = aux_table(cfg.aux_features) if cfg.aux_features else None
    backbone = create_backbone(cfg.model, cfg.pretrained, cfg.drop_path, cfg.img_size)
    prov = provenance(backbone)
    if cfg.grad_checkpointing:
        backbone.set_grad_checkpointing(True)
    model = Classifier(backbone, n_aux=0 if aux is None else aux.shape[1], aux_hidden=cfg.aux_hidden,
                       aux_dropout=cfg.aux_dropout, head_dropout=cfg.head_dropout, alpha_init=cfg.alpha_init)
    if aux is not None:  # training-fold-only normalisation statistics
        a_tr = torch.tensor(aux.loc[tr["id"]].to_numpy(np.float32))
        model.set_feature_stats(a_tr.mean(0), a_tr.std(0))
    dcfg = timm.data.resolve_data_config({}, model=backbone)
    root = DATASET_DIR / "train"
    mk = lambda rows, aug, view=-1: GalaxyDataset(rows, root, cfg.img_size, dcfg["mean"], dcfg["std"], aug, aux,
                                                  cfg.aux_features, cfg.aux_mode, cfg.seed + cfg.fold, view)
    ds_tr = mk(tr, make_config(cfg.aug_profile, **{k: tuple(v) if isinstance(v, list) else v for k, v in cfg.aug.items()}))
    ds_va = mk(va, None)
    pin = device.type == "cuda"
    workers = 0 if smoke else cfg.num_workers
    g = torch.Generator()
    if cfg.sampler == "class_sqrt":
        n = np.bincount(tr.label, minlength=NUM_CLASSES)
        base = WeightedRandomSampler(torch.tensor(1 / np.sqrt(n[tr.label]), dtype=torch.double), len(tr), generator=g)
    else:
        base = RandomSampler(ds_tr, generator=g)
    sampler = EpochSampler(base, len(ds_tr))
    dl_tr = DataLoader(ds_tr, cfg.batch_size, sampler=sampler, num_workers=workers, pin_memory=pin, drop_last=True,
                       persistent_workers=workers > 0)
    dl_va = DataLoader(ds_va, cfg.batch_size * 2, num_workers=workers, pin_memory=pin, persistent_workers=workers > 0)

    model.to(device)
    if "swin" in cfg.model and cfg.channels_last:  # Swin window ops fail with channels_last (measured on MPS)
        cfg.channels_last = False
    if cfg.channels_last:
        model.to(memory_format=torch.channels_last)
    groups = param_groups(model, cfg.weight_decay, cfg.layer_decay)
    opt = torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.999))
    dtype = amp_dtype(cfg, device)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16 and device.type == "cuda")
    # warmup ramps the EMA decay from 0 so early epochs are not dominated by the random initial head
    ema = ModelEmaV3(model, decay=cfg.ema_decay, use_warmup=True) if cfg.ema_decay > 0 else None
    cw = class_weights(tr.label.to_numpy(), cfg.class_weight)
    cw = None if cw is None else cw.to(device)
    steps_per_epoch = max(len(dl_tr) // cfg.grad_accum, 1)
    total, warmup = steps_per_epoch * cfg.epochs, int(steps_per_epoch * cfg.warmup_epochs)

    state = dict(epoch=0, step=0, best=-1.0, bad=0, history=[])
    ck_last = run_dir / "checkpoint_last.pt"
    if ck_last.exists() and not smoke:
        ck = torch.load(ck_last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        if ema is not None:
            ema.load_state_dict(ck["ema"])
        state = ck["state"]
        torch.set_rng_state(ck["rng"]["torch"]); np.random.set_state(ck["rng"]["numpy"]); random.setstate(ck["rng"]["python"])
        print(f"[resume] {run_dir} from epoch {state['epoch']}")

    y_va = va.label.to_numpy()
    t_start = time.time()
    while state["epoch"] < cfg.epochs:
        ep = state["epoch"]
        sampler.epoch = ep
        g.manual_seed(cfg.seed * 1000 + cfg.fold * 100 + ep)  # order depends only on (seed, fold, epoch): resume-safe
        model.train()
        t0, seen, run_loss = time.time(), 0, 0.0
        opt.zero_grad(set_to_none=True)
        for it, (x, a, y, w) in enumerate(dl_tr):
            x = x.to(device, non_blocking=True)
            if cfg.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            a = a.to(device) if a.numel() else None
            y, w = y.to(device), w.to(device)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                loss = loss_fn(model(x, a), y, w, cw, cfg) / cfg.grad_accum
            scaler.scale(loss).backward()
            if (it + 1) % cfg.grad_accum == 0:
                f = lr_factor(state["step"], total, warmup, cfg.min_lr_ratio)
                for gr in opt.param_groups:
                    gr["lr"] = cfg.lr * gr.get("lr_scale", 1.0) * f
                if cfg.clip_grad:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model, step=state["step"])
                state["step"] += 1
            run_loss += loss.item() * cfg.grad_accum * len(y)
            seen += len(y)
        train_time = time.time() - t0
        eval_model = ema.module if ema is not None else model
        p = predict(eval_model, dl_va, device, dtype)
        m = compute_classification_metrics(y_va, p.argmax(1))
        val_loss = float(F.nll_loss(torch.log(torch.tensor(p).clamp_min(1e-8)), torch.tensor(y_va)).item())
        row = dict(epoch=ep + 1, train_loss=run_loss / max(seen, 1), val_loss=val_loss, val_wf1=m["weighted_f1"],
                   val_macro_f1=m["macro_f1"], val_acc=m["accuracy"], lr=opt.param_groups[-1]["lr"],
                   train_img_per_s=seen / max(train_time, 1e-9), epoch_s=time.time() - t0, mem_gb=_mem(device),
                   alpha=float(model.alpha.item()) if model.n_aux else float("nan"))
        state["history"].append(row)
        improved = m["weighted_f1"] > state["best"]
        if improved:
            state["best"], state["bad"] = m["weighted_f1"], 0
            torch.save({"model": eval_model.state_dict(), "config": asdict(cfg), "epoch": ep + 1, "val_wf1": m["weighted_f1"]},
                       run_dir / "checkpoint_best.pt")
        else:
            state["bad"] += 1
        state["epoch"] = ep + 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "ema": ema.state_dict() if ema is not None else None, "state": state,
                    "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}}, ck_last)
        pd.DataFrame(state["history"]).to_csv(run_dir / "history.csv", index=False)
        print(f"[{cfg.name} f{cfg.fold}] ep {ep + 1:02d} loss {row['train_loss']:.4f} val WF1 {row['val_wf1']:.4f} "
              f"macro {row['val_macro_f1']:.4f} {row['train_img_per_s']:.0f} img/s {'*' if improved else ''}", flush=True)
        if state["bad"] >= cfg.patience:
            print(f"[{cfg.name} f{cfg.fold}] early stop at epoch {ep + 1}")
            break
        aborted = [r for r in cfg.abort_rules if ep + 1 == r[0] and state["best"] < r[1]]
        if aborted:
            print(f"[{cfg.name} f{cfg.fold}] aborted by rule {aborted[0]} (best {state['best']:.4f})")
            break

    # final evaluation of the best checkpoint, with D4 TTA
    best = torch.load(run_dir / "checkpoint_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    n_views = 8 if cfg.tta == "d4" else 1
    ds_tta = mk(va, None, -2 if n_views > 1 else -1)  # one dataset/loader for all views: index = view * n + i
    dl_tta = DataLoader(ds_tta, cfg.batch_size * 2, sampler=range(n_views * len(ds_tta)), num_workers=workers)
    probs = predict(model, dl_tta, device, dtype).reshape(n_views, len(ds_tta), NUM_CLASSES).mean(0)
    m = compute_classification_metrics(y_va, probs.argmax(1))
    oof = va[["id", "label", "fold"]].copy()
    oof[[f"p{c}" for c in range(NUM_CLASSES)]] = probs
    oof.to_csv(run_dir / "oof.csv", index=False)
    pd.DataFrame(m["confusion_matrix"]).to_csv(run_dir / "confusion.csv")
    hist = pd.DataFrame(state["history"])
    plot_curves(hist, run_dir / "curves.png")
    corr = {}
    for cname, kw in CORRUPTIONS.items():  # single view, no TTA: robustness of the model itself
        ds_c = GalaxyDataset(va, root, cfg.img_size, dcfg["mean"], dcfg["std"], make_config("none", **kw), aux, cfg.aux_features,
                             cfg.aux_mode, CORRUPTION_SEED)
        pc_ = predict(model, DataLoader(ds_c, cfg.batch_size * 2, num_workers=workers), device, dtype)
        corr[cname] = compute_classification_metrics(y_va, pc_.argmax(1))["weighted_f1"]
    res = dict(name=cfg.name, fold=cfg.fold, model=cfg.model, provenance=prov, best_epoch=int(best["epoch"]),
               epochs_ran=int(state["epoch"]),
               val_wf1_no_tta=float(best["val_wf1"]), val_wf1=m["weighted_f1"], val_macro_f1=m["macro_f1"], val_acc=m["accuracy"],
               per_class_f1=m["per_class_f1"], corruption_wf1=corr, peak_mem_gb=float(hist.mem_gb.max()), n_train=len(tr), n_val=len(va), tta=cfg.tta, device=str(device),
               amp=str(dtype), train_minutes=(time.time() - t_start) / 60,
               mean_train_img_per_s=float(hist.train_img_per_s.mean()), smoke=smoke)
    if len(cand):  # unconfirmed alien candidates: reported separately, never in the headline metric
        pc = predict(model, DataLoader(mk(cand, None), cfg.batch_size, num_workers=0), device, dtype)
        res["alien_candidates"] = dict(zip(cand.id, map(int, pc.argmax(1))))
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2) + "\n")
    if not smoke:
        ck_last.unlink(missing_ok=True)  # finished: keep only the best weights
    return res


def parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for p in pairs:
        k, v = p.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value (JSON values)")
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 2 epochs, no workers")
    a = ap.parse_args()
    ov = parse_overrides(a.set) | {"fold": a.fold}
    if a.smoke:
        ov = {"limit_train": 160, "limit_val": 80, "epochs": 2, "batch_size": 16, "tta": "none"} | ov
    cfg = RunConfig.from_file(a.config, ov)
    if a.smoke:
        cfg.name += "__smoke"
    print(json.dumps(run(cfg, smoke=a.smoke), indent=2))


if __name__ == "__main__":
    main()
