"""Two-stage LLRD trainer, dual Clean/Overexposed CV logger, and 5-fold OOF stitcher."""

from __future__ import annotations

import gc
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.cleaning import DEFAULT_CLEAN_FOLDS, DEFAULT_TRAIN_DIR
from data.dataset import preload_images
from eval.metrics import compute_classification_metrics
from model.overnight import CKPT_ROOT, NUM_CLASSES, OUT_ROOT, write_csv_atomic, write_json_atomic
from model.overnight.backbones import (
    auto_vram_schedule,
    build_backbone,
    build_llrd_param_groups,
    freeze_backbone_for_stage1,
    get_backbone_spec,
    select_amp_dtype,
    unfreeze_all,
)
from model.overnight.losses import (
    apply_mixup,
    kd_distillation_loss,
    make_soft_targets,
    soft_target_ce_loss,
    soft_target_focal_loss,
)
from model.overnight.splits import DEFAULT_OVEREXPOSED_FOLDS, ensure_splits
from model.overnight.transforms import (
    ContrastRestorePreprocess,
    IndexedWeightedDataset,
    WeightedGalaxyDataset,
    build_eval_transform,
    build_train_transform,
)
from model.overnight.tta import predict_tensor_tta8, save_npy_atomic


@dataclass(frozen=True)
class OvernightTrainConfig:
    """Configuration for one fold of an overnight experiment."""

    experiment_name: str
    backbone_key: str
    fold: int = 0
    loss_type: str = "ce"  # "ce" | "focal" | "kd"
    focal_gamma: float = 1.75
    label_smoothing: float = 0.08
    mixup_alpha: float = 0.3
    mixup_p: float = 0.5
    include_overexposed: bool = False
    restore_mode: str = "gamma"
    overexposed_weight: float = 0.4
    photo_profile: str = "mild"
    stage1_epochs: int | None = None
    stage2_epochs: int | None = None
    stage2_warmup: int | None = None
    patience: int | None = None
    batch_size: int | None = None
    grad_accum: int | None = None
    grad_checkpointing: bool | None = None
    kd_temperature: float = 3.0
    kd_alpha: float = 0.5
    seed: int = 42
    num_workers: int = 6
    out_root: Path = OUT_ROOT
    ckpt_root: Path = CKPT_ROOT
    enable_internal_diagnostics: bool = False
    diag_track_update_ratio: bool = True

    @property
    def run_dir(self) -> Path:
        return self.out_root / self.experiment_name / f"fold{self.fold}"

    @property
    def ckpt_path(self) -> Path:
        return self.ckpt_root / self.experiment_name / f"{self.experiment_name}__fold{self.fold}.pt"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def _build_stage2_scheduler(optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int):
    if epochs <= 1:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1, eta_min=1e-6)
    effective_warmup = min(warmup_epochs, epochs - 1)
    if effective_warmup <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=effective_warmup
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - effective_warmup, eta_min=1e-6
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[effective_warmup]
    )


@torch.inference_mode()
def _evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    channels_last: bool,
    return_probs: bool = False,
) -> tuple[float, dict] | tuple[float, dict, np.ndarray, np.ndarray]:
    model.eval()
    amp_dtype = select_amp_dtype(device)
    total_loss = 0.0
    total_n = 0
    targets: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    probs_list: list[np.ndarray] = []

    for x, y, _w in loader:
        x = x.to(device, non_blocking=True)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x).float()
            loss = F.cross_entropy(logits, y)
        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        targets.append(y.cpu().numpy())
        preds.append(logits.argmax(dim=1).cpu().numpy())
        if return_probs:
            probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())

    y_true = np.concatenate(targets, axis=0)
    y_pred = np.concatenate(preds, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=NUM_CLASSES)
    mean_loss = total_loss / max(1, total_n)
    if return_probs:
        return mean_loss, metrics, y_true, np.concatenate(probs_list, axis=0)
    return mean_loss, metrics


def _compute_train_loss(
    cfg: OvernightTrainConfig,
    logits: torch.Tensor,
    y_soft: torch.Tensor,
    w: torch.Tensor,
    teacher_logits: torch.Tensor | None,
) -> torch.Tensor:
    if cfg.loss_type == "ce":
        return soft_target_ce_loss(logits, y_soft, sample_weights=w)
    if cfg.loss_type == "focal":
        return soft_target_focal_loss(logits, y_soft, gamma=cfg.focal_gamma, sample_weights=w)
    if cfg.loss_type == "kd":
        if teacher_logits is None:
            raise ValueError("loss_type='kd' requires teacher_logits.")
        return kd_distillation_loss(
            student_logits=logits,
            teacher_logits=teacher_logits,
            y_soft=y_soft,
            temperature=cfg.kd_temperature,
            alpha_kd=cfg.kd_alpha,
            sample_weights=w,
        )
    raise ValueError(f"Unknown loss_type '{cfg.loss_type}'.")


def _run_train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    cfg: OvernightTrainConfig,
    device: torch.device,
    use_amp: bool,
    channels_last: bool,
    grad_accum: int,
    rng: np.random.Generator,
    teacher_logits_table: torch.Tensor | None = None,
    scaler: torch.amp.GradScaler | None = None,
    diag_monitor=None,
) -> float:
    model.train()
    amp_dtype = select_amp_dtype(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_batches = len(loader)
    if n_batches == 0:
        raise RuntimeError("Empty training DataLoader.")

    loss_sum = 0.0
    sample_n = 0
    window = 1
    opt_step = 0
    is_kd = cfg.loss_type == "kd"

    for b_idx, batch in enumerate(loader):
        if b_idx % grad_accum == 0:
            window = min(grad_accum, n_batches - b_idx)
            optimizer.zero_grad(set_to_none=True)

        if is_kd:
            src_idx, x, y, w = batch
            src_idx = src_idx.to(device, non_blocking=True)
            if teacher_logits_table is None:
                raise ValueError("KD training requires teacher_logits_table.")
            t_logits = teacher_logits_table[src_idx]
        else:
            x, y, w = batch
            t_logits = None

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        w = w.to(device, non_blocking=True, dtype=torch.float32)

        y_soft = make_soft_targets(y, num_classes=NUM_CLASSES, label_smoothing=cfg.label_smoothing)
        if not is_kd:
            x, y_soft, w = apply_mixup(
                x, y_soft, w, alpha=cfg.mixup_alpha, p=cfg.mixup_p, rng=rng
            )

        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
            loss = _compute_train_loss(cfg, logits.float(), y_soft, w, t_logits)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss ({loss.item()}) in {cfg.experiment_name} fold {cfg.fold}.")

        scaled_loss = loss / float(window)
        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        bs = x.size(0)
        loss_sum += float(loss.item()) * bs
        sample_n += bs

        if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == n_batches:
            if scaler is not None:
                scaler.unscale_(optimizer)
                if diag_monitor is not None:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0))
                    diag_monitor.record_backward_step(
                        grad_norm_pre_clip=grad_norm,
                        clip_max_norm=1.0,
                        capture_layer_grads=(opt_step == 0),
                    )
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                if diag_monitor is not None:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0))
                    diag_monitor.record_backward_step(
                        grad_norm_pre_clip=grad_norm,
                        clip_max_norm=1.0,
                        capture_layer_grads=(opt_step == 0),
                    )
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
            opt_step += 1

    return loss_sum / max(1, sample_n)


def fold_is_complete(cfg: OvernightTrainConfig) -> bool:
    """Return True when all fold checkpoints, metrics, and 8x TTA OOF arrays exist."""
    run_dir = cfg.run_dir
    required = (
        cfg.ckpt_path,
        run_dir / "metrics.json",
        run_dir / "history.csv",
        run_dir / "val_clean_probs_tta8.npy",
        run_dir / "val_clean_logits_tta8.npy",
        run_dir / "val_overexposed_probs_tta8.npy",
    )
    return all(p.exists() for p in required)


def train_overnight_fold(
    cfg: OvernightTrainConfig,
    clean_df: pd.DataFrame | None = None,
    ov_df: pd.DataFrame | None = None,
    clean_images: torch.Tensor | None = None,
    ov_images: torch.Tensor | None = None,
    teacher_logits_clean: np.ndarray | None = None,
    extra_images: torch.Tensor | None = None,
    extra_labels: np.ndarray | None = None,
    extra_weights: np.ndarray | None = None,
    force: bool = False,
) -> dict:
    """Train one fold with 2-stage LLRD, dual Clean/Overexposed logging, and 8x TTA val."""
    if fold_is_complete(cfg) and not force:
        return json_load(cfg.run_dir / "metrics.json")

    if clean_df is None or ov_df is None:
        clean_df, ov_df = ensure_splits()
    if clean_images is None:
        clean_images = preload_images(clean_df["id"].tolist(), DEFAULT_TRAIN_DIR)
    if ov_images is None:
        ov_images = preload_images(ov_df["id"].tolist(), DEFAULT_TRAIN_DIR)

    spec = get_backbone_spec(cfg.backbone_key)
    s1_epochs = int(spec.stage1_epochs if cfg.stage1_epochs is None else cfg.stage1_epochs)
    s2_epochs = int(spec.stage2_epochs if cfg.stage2_epochs is None else cfg.stage2_epochs)
    s2_warmup = int(spec.stage2_warmup if cfg.stage2_warmup is None else cfg.stage2_warmup)
    patience = int(spec.patience if cfg.patience is None else cfg.patience)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    auto_bs, auto_accum, auto_gc = auto_vram_schedule(spec, device)
    batch_size = int(auto_bs if cfg.batch_size is None else cfg.batch_size)
    grad_accum = int(auto_accum if cfg.grad_accum is None else cfg.grad_accum)
    grad_ckpt = bool(auto_gc if cfg.grad_checkpointing is None else cfg.grad_checkpointing)
    eff_workers = min(int(cfg.num_workers), max(0, (os.cpu_count() or 4)))

    attempts: list[tuple[int, int, bool]] = [(batch_size, grad_accum, grad_ckpt)]
    if not grad_ckpt:
        attempts.append((batch_size, grad_accum, True))
    cur = batch_size
    while cur > 4:
        cur = max(4, cur // 2)
        attempts.append((cur, max(1, 32 // cur), True))

    for idx, (cur_bs, cur_accum, cur_gc) in enumerate(attempts):
        try:
            return _train_overnight_fold_once(
                cfg=cfg,
                spec=spec,
                s1_epochs=s1_epochs,
                s2_epochs=s2_epochs,
                s2_warmup=s2_warmup,
                patience=patience,
                batch_size=cur_bs,
                grad_accum=cur_accum,
                grad_ckpt=cur_gc,
                eff_workers=eff_workers,
                device=device,
                clean_df=clean_df,
                ov_df=ov_df,
                clean_images=clean_images,
                ov_images=ov_images,
                teacher_logits_clean=teacher_logits_clean,
                extra_images=extra_images,
                extra_labels=extra_labels,
                extra_weights=extra_weights,
            )
        except torch.cuda.OutOfMemoryError:
            if idx + 1 >= len(attempts):
                raise
            next_bs, next_accum, next_gc = attempts[idx + 1]
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"[{cfg.experiment_name} | fold {cfg.fold}] CUDA OOM at bs={cur_bs} grad_ckpt={cur_gc}; "
                f"retrying with bs={next_bs} grad_accum={next_accum} grad_ckpt={next_gc}",
                flush=True,
            )


def _train_overnight_fold_once(
    cfg: OvernightTrainConfig,
    spec,
    s1_epochs: int,
    s2_epochs: int,
    s2_warmup: int,
    patience: int,
    batch_size: int,
    grad_accum: int,
    grad_ckpt: bool,
    eff_workers: int,
    device: torch.device,
    clean_df: pd.DataFrame,
    ov_df: pd.DataFrame,
    clean_images: torch.Tensor,
    ov_images: torch.Tensor,
    teacher_logits_clean: np.ndarray | None,
    extra_images: torch.Tensor | None,
    extra_labels: np.ndarray | None,
    extra_weights: np.ndarray | None,
) -> dict:
    _set_seed(cfg.seed + cfg.fold)
    rng = np.random.default_rng(cfg.seed + cfg.fold)

    use_amp = device.type == "cuda"
    amp_dtype = select_amp_dtype(device)
    use_fused = use_amp and (amp_dtype == torch.bfloat16)
    scaler = torch.amp.GradScaler("cuda") if (use_amp and amp_dtype == torch.float16) else None
    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    model, mean, std = build_backbone(cfg.backbone_key, pretrained=True, grad_checkpointing=grad_ckpt)
    model = model.to(device)

    # Assemble training pool (clean fold != k, plus optional overexposed and pseudo-labeled extras)
    clean_fold_arr = clean_df["fold"].to_numpy(dtype=np.int64)
    clean_labels_arr = clean_df["label"].to_numpy(dtype=np.int64)
    clean_train_mask = clean_fold_arr != cfg.fold
    clean_val_idx = np.where(clean_fold_arr == cfg.fold)[0]
    ov_val_idx = np.where(ov_df["matched_fold"].to_numpy(dtype=np.int64) == cfg.fold)[0]

    train_image_parts: list[torch.Tensor] = [clean_images]
    train_label_parts: list[np.ndarray] = [clean_labels_arr]
    train_weight_parts: list[np.ndarray] = [np.ones(len(clean_df), dtype=np.float32)]
    train_is_ov_parts: list[np.ndarray] = [np.zeros(len(clean_df), dtype=bool)]
    train_indices_parts: list[np.ndarray] = [np.where(clean_train_mask)[0]]
    offset = len(clean_images)

    if cfg.include_overexposed:
        ov_fold_arr = ov_df["matched_fold"].to_numpy(dtype=np.int64)
        ov_labels_arr = ov_df["true_label"].to_numpy(dtype=np.int64)
        ov_train_local = np.where(ov_fold_arr != cfg.fold)[0]
        train_image_parts.append(ov_images)
        train_label_parts.append(ov_labels_arr)
        train_weight_parts.append(np.full(len(ov_df), float(cfg.overexposed_weight), dtype=np.float32))
        train_is_ov_parts.append(np.ones(len(ov_df), dtype=bool))
        train_indices_parts.append(ov_train_local + offset)
        offset += len(ov_images)

    if extra_images is not None and extra_labels is not None and len(extra_images) > 0:
        n_extra = len(extra_images)
        w_extra = (
            np.full(n_extra, 0.5, dtype=np.float32)
            if extra_weights is None
            else np.asarray(extra_weights, dtype=np.float32)
        )
        train_image_parts.append(extra_images)
        train_label_parts.append(np.asarray(extra_labels, dtype=np.int64))
        train_weight_parts.append(w_extra)
        train_is_ov_parts.append(np.zeros(n_extra, dtype=bool))
        train_indices_parts.append(np.arange(n_extra, dtype=np.int64) + offset)

    pool_images = train_image_parts[0] if len(train_image_parts) == 1 else torch.cat(train_image_parts, dim=0)
    pool_labels = torch.tensor(np.concatenate(train_label_parts), dtype=torch.long)
    pool_weights = np.concatenate(train_weight_parts)
    pool_is_ov = np.concatenate(train_is_ov_parts)
    train_indices = np.concatenate(train_indices_parts)

    clean_train_tfm = build_train_transform(
        spec.img_size, mean=mean, std=std, restore_mode=None, photo_profile=cfg.photo_profile
    )
    ov_train_tfm = build_train_transform(
        spec.img_size,
        mean=mean,
        std=std,
        restore_mode=cfg.restore_mode if cfg.include_overexposed else None,
        photo_profile=cfg.photo_profile,
    )
    eval_tfm = build_eval_transform(spec.img_size, mean=mean, std=std, restore_mode=None)

    base_train_ds = WeightedGalaxyDataset(
        images=pool_images,
        labels=pool_labels,
        indices=train_indices,
        sample_weights=pool_weights,
        is_overexposed=pool_is_ov,
        clean_transform=clean_train_tfm,
        ov_transform=ov_train_tfm,
    )
    train_ds = IndexedWeightedDataset(base_train_ds) if cfg.loss_type == "kd" else base_train_ds

    clean_val_ds = WeightedGalaxyDataset(
        images=clean_images,
        labels=torch.tensor(clean_labels_arr, dtype=torch.long),
        indices=clean_val_idx,
        clean_transform=eval_tfm,
    )
    ov_val_ds = WeightedGalaxyDataset(
        images=ov_images,
        labels=torch.tensor(ov_df["true_label"].to_numpy(dtype=np.int64), dtype=torch.long),
        indices=ov_val_idx,
        clean_transform=eval_tfm,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=eff_workers,
        pin_memory=True,
        persistent_workers=(eff_workers > 0),
    )
    clean_val_loader = DataLoader(
        clean_val_ds,
        batch_size=64,
        shuffle=False,
        num_workers=eff_workers,
        pin_memory=True,
    )
    ov_val_loader = DataLoader(
        ov_val_ds,
        batch_size=64,
        shuffle=False,
        num_workers=eff_workers,
        pin_memory=True,
    )

    teacher_logits_table = None
    if cfg.loss_type == "kd":
        if teacher_logits_clean is None:
            raise ValueError("teacher_logits_clean must be provided when loss_type='kd'.")
        teacher_logits_table = torch.tensor(teacher_logits_clean, dtype=torch.float32, device=device)

    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cfg.ckpt_path
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    total_epochs = s1_epochs + s2_epochs
    best_clean_wf1 = -1.0
    best_epoch = 0
    best_stage = 1
    no_improve = 0
    history_rows: list[dict] = []

    t0 = time.perf_counter()
    print(
        f"[{cfg.experiment_name} | fold {cfg.fold}] start | backbone={cfg.backbone_key} "
        f"loss={cfg.loss_type} ov_train={cfg.include_overexposed} "
        f"train={len(train_ds)} val_clean={len(clean_val_ds)} val_ov={len(ov_val_ds)} "
        f"bs={batch_size}x{grad_accum} epochs={s1_epochs}+{s2_epochs} "
        f"amp={str(amp_dtype).replace('torch.', '')} gc={int(grad_ckpt)}",
        flush=True,
    )

    diag_monitor = None
    diag_dist_fn = None
    diag_cal_fn = None
    if cfg.enable_internal_diagnostics:
        from diagnostics.external import compute_calibration_metrics, compute_distribution_stats
        from diagnostics.internal import InternalDiagnosticsMonitor

        diag_monitor = InternalDiagnosticsMonitor(
            model=model,
            out_path=run_dir / "diagnostics.jsonl",
            track_update_ratio=cfg.diag_track_update_ratio,
        )
        diag_dist_fn = compute_distribution_stats
        diag_cal_fn = compute_calibration_metrics

    def _run_epoch_and_eval(
        global_epoch: int,
        stage: int,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
    ) -> bool:
        nonlocal best_clean_wf1, best_epoch, best_stage, no_improve
        ep_t0 = time.perf_counter()
        max_lr = max(float(pg["lr"]) for pg in optimizer.param_groups)
        min_lr = min(float(pg["lr"]) for pg in optimizer.param_groups)
        if diag_monitor is not None:
            diag_monitor.begin_epoch(global_epoch, stage=stage)
        tr_loss = _run_train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            cfg=cfg,
            device=device,
            use_amp=use_amp,
            channels_last=spec.channels_last,
            grad_accum=grad_accum,
            rng=rng,
            teacher_logits_table=teacher_logits_table,
            scaler=scaler,
            diag_monitor=diag_monitor,
        )
        scheduler.step()

        if diag_monitor is not None:
            clean_loss, clean_m, clean_y_np, clean_probs_np = _evaluate_loader(
                model, clean_val_loader, device, use_amp, spec.channels_last, return_probs=True
            )
            ov_loss, ov_m, ov_y_np, ov_probs_np = _evaluate_loader(
                model, ov_val_loader, device, use_amp, spec.channels_last, return_probs=True
            )
        else:
            clean_loss, clean_m = _evaluate_loader(model, clean_val_loader, device, use_amp, spec.channels_last)
            ov_loss, ov_m = _evaluate_loader(model, ov_val_loader, device, use_amp, spec.channels_last)

        clean_wf1 = float(clean_m["weighted_f1"])
        clean_acc = float(clean_m["accuracy"])
        ov_wf1 = float(ov_m["weighted_f1"])
        ov_acc = float(ov_m["accuracy"])

        improved = (best_clean_wf1 < 0.0) or (clean_wf1 > best_clean_wf1 + 1e-4)
        if improved:
            best_clean_wf1 = clean_wf1
            best_epoch = global_epoch
            best_stage = stage
            no_improve = 0
            tmp_ckpt = ckpt_path.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), tmp_ckpt)
            tmp_ckpt.replace(ckpt_path)
        elif stage == 2:
            no_improve += 1

        ep_sec = time.perf_counter() - ep_t0
        history_rows.append(
            {
                "epoch": global_epoch,
                "stage": stage,
                "train_loss": round(tr_loss, 6),
                "clean_val_loss": round(clean_loss, 6),
                "clean_val_wf1": clean_wf1,
                "clean_val_mf1": float(clean_m["macro_f1"]),
                "clean_val_acc": clean_acc,
                "ov_val_loss": round(ov_loss, 6),
                "ov_val_wf1": ov_wf1,
                "ov_val_acc": ov_acc,
                "min_lr": min_lr,
                "max_lr": max_lr,
                "epoch_sec": round(ep_sec, 2),
                "improved": improved,
            }
        )
        if diag_monitor is not None and diag_dist_fn is not None and diag_cal_fn is not None:
            c_dist = diag_dist_fn(clean_probs_np)
            c_cal = diag_cal_fn(clean_probs_np, clean_y_np)
            o_dist = diag_dist_fn(ov_probs_np)
            diag_monitor.end_epoch(
                epoch=global_epoch,
                stage=stage,
                optimizer=optimizer,
                train_loss=tr_loss,
                val_summary={
                    "clean_val_loss": round(clean_loss, 6),
                    "clean_val_wf1": clean_wf1,
                    "clean_val_acc": clean_acc,
                    "clean_mean_conf": c_dist["confidence"]["mean"],
                    "clean_mean_entropy": c_dist["entropy"]["mean"],
                    "clean_ece": c_cal["ece"],
                    "ov_val_loss": round(ov_loss, 6),
                    "ov_val_wf1": ov_wf1,
                    "ov_val_acc": ov_acc,
                    "ov_mean_conf": o_dist["confidence"]["mean"],
                    "ov_mean_entropy": o_dist["entropy"]["mean"],
                },
            )
        print(
            f"  ep {global_epoch:02d}/{total_epochs:02d} [s{stage}] | tr_loss={tr_loss:.4f} | "
            f"clean_wf1={clean_wf1:.4f} clean_acc={clean_acc:.4f} | "
            f"ov_wf1={ov_wf1:.4f} ov_acc={ov_acc:.4f} ({ep_sec:.1f}s){' *' if improved else ''}",
            flush=True,
        )
        return stage == 2 and no_improve >= patience

    try:
        # Stage 1: Frozen-backbone head warmup
        if s1_epochs > 0:
            s1_groups = freeze_backbone_for_stage1(model, cfg.backbone_key)
            opt1 = torch.optim.AdamW(s1_groups, fused=use_fused)
            sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt1, T_max=max(1, s1_epochs), eta_min=spec.stage1_lr * 0.2
            )
            for ep in range(1, s1_epochs + 1):
                _run_epoch_and_eval(ep, stage=1, optimizer=opt1, scheduler=sched1)
            del opt1, sched1

        # Stage 2: Unfreeze all with LLRD + warmup + cosine annealing
        no_improve = 0
        if s2_epochs > 0:
            unfreeze_all(model)
            s2_groups = build_llrd_param_groups(
                model=model,
                key=cfg.backbone_key,
                base_lr=spec.base_lr,
                llrd=spec.llrd,
                weight_decay=spec.weight_decay,
                head_lr_mult=2.0,
            )
            opt2 = torch.optim.AdamW(s2_groups, fused=use_fused)
            sched2 = _build_stage2_scheduler(opt2, epochs=s2_epochs, warmup_epochs=s2_warmup)
            for ep in range(s1_epochs + 1, total_epochs + 1):
                should_stop = _run_epoch_and_eval(ep, stage=2, optimizer=opt2, scheduler=sched2)
                if should_stop:
                    print(
                        f"[{cfg.experiment_name} | fold {cfg.fold}] early stop at ep {ep} (best ep {best_epoch})",
                        flush=True,
                    )
                    break
            del opt2, sched2
    finally:
        if diag_monitor is not None:
            diag_monitor.detach()

    train_time_sec = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if use_amp else 0.0

    # Reload best checkpoint and evaluate with 8x dihedral TTA
    best_state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_state)
    model = model.to(device)
    if spec.channels_last:
        model = model.to(memory_format=torch.channels_last)

    clean_probs_tta8, clean_logits_tta8 = predict_tensor_tta8(
        model=model,
        images_uint8=clean_images,
        indices=clean_val_idx,
        img_size=spec.img_size,
        mean=mean,
        std=std,
        batch_size=64,
        channels_last=spec.channels_last,
        restore_fn=None,
        device=device,
    )
    ov_probs_tta8, ov_logits_tta8 = predict_tensor_tta8(
        model=model,
        images_uint8=ov_images,
        indices=ov_val_idx,
        img_size=spec.img_size,
        mean=mean,
        std=std,
        batch_size=64,
        channels_last=spec.channels_last,
        restore_fn=None,
        device=device,
    )
    restore_eval = ContrastRestorePreprocess(mode=cfg.restore_mode)
    ov_restored_probs_tta8, _ = predict_tensor_tta8(
        model=model,
        images_uint8=ov_images,
        indices=ov_val_idx,
        img_size=spec.img_size,
        mean=mean,
        std=std,
        batch_size=64,
        channels_last=spec.channels_last,
        restore_fn=restore_eval,
        device=device,
    )

    y_clean_val = clean_labels_arr[clean_val_idx]
    y_ov_val = ov_df["true_label"].to_numpy(dtype=np.int64)[ov_val_idx]

    clean_m_tta8 = compute_classification_metrics(y_clean_val, clean_probs_tta8.argmax(axis=1), num_classes=NUM_CLASSES)
    ov_m_tta8 = compute_classification_metrics(y_ov_val, ov_probs_tta8.argmax(axis=1), num_classes=NUM_CLASSES)
    ov_rest_m_tta8 = compute_classification_metrics(
        y_ov_val, ov_restored_probs_tta8.argmax(axis=1), num_classes=NUM_CLASSES
    )

    save_npy_atomic(clean_probs_tta8, run_dir / "val_clean_probs_tta8.npy")
    save_npy_atomic(clean_logits_tta8, run_dir / "val_clean_logits_tta8.npy")
    save_npy_atomic(ov_probs_tta8, run_dir / "val_overexposed_probs_tta8.npy")
    save_npy_atomic(ov_logits_tta8, run_dir / "val_overexposed_logits_tta8.npy")
    save_npy_atomic(ov_restored_probs_tta8, run_dir / "val_overexposed_restored_probs_tta8.npy")
    write_csv_atomic(pd.DataFrame(history_rows), run_dir / "history.csv")

    payload = {
        "experiment_name": cfg.experiment_name,
        "backbone_key": cfg.backbone_key,
        "timm_name": spec.timm_name,
        "fold": int(cfg.fold),
        "loss_type": cfg.loss_type,
        "include_overexposed": bool(cfg.include_overexposed),
        "restore_mode": cfg.restore_mode,
        "overexposed_weight": float(cfg.overexposed_weight) if cfg.include_overexposed else 0.0,
        "train_count": int(len(train_ds)),
        "val_clean_count": int(len(clean_val_idx)),
        "val_overexposed_count": int(len(ov_val_idx)),
        "best_epoch": int(best_epoch),
        "best_stage": int(best_stage),
        "epochs_ran": int(len(history_rows)),
        "best_val_clean_wf1_1x": float(best_clean_wf1),
        "clean_val_wf1_tta8": float(clean_m_tta8["weighted_f1"]),
        "clean_val_mf1_tta8": float(clean_m_tta8["macro_f1"]),
        "clean_val_acc_tta8": float(clean_m_tta8["accuracy"]),
        "clean_val_per_class_f1_tta8": clean_m_tta8["per_class_f1"],
        "clean_val_confusion_matrix_tta8": clean_m_tta8["confusion_matrix"],
        "overexposed_val_wf1_tta8": float(ov_m_tta8["weighted_f1"]),
        "overexposed_val_acc_tta8": float(ov_m_tta8["accuracy"]),
        "overexposed_restored_val_wf1_tta8": float(ov_rest_m_tta8["weighted_f1"]),
        "overexposed_restored_val_acc_tta8": float(ov_rest_m_tta8["accuracy"]),
        "peak_vram_mb": round(float(peak_vram_mb), 1),
        "train_time_sec": round(float(train_time_sec), 2),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
    }
    write_json_atomic(payload, run_dir / "metrics.json")

    print(
        f"[{cfg.experiment_name} | fold {cfg.fold}] done in {train_time_sec:.1f}s | best_ep={best_epoch} | "
        f"clean_tta8_wf1={payload['clean_val_wf1_tta8']:.4f} "
        f"ov_raw_tta8_wf1={payload['overexposed_val_wf1_tta8']:.4f} "
        f"ov_rest_tta8_wf1={payload['overexposed_restored_val_wf1_tta8']:.4f} "
        f"vram={peak_vram_mb:.0f}MB",
        flush=True,
    )

    del model, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def json_load(path: Path) -> dict:
    """Read a JSON file into a dict."""
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def stitch_5fold_oof(
    experiment_dir: Path,
    clean_df: pd.DataFrame | None = None,
    ov_df: pd.DataFrame | None = None,
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict:
    """Assemble full 5-fold 8x-TTA OOF probabilities, metrics, and confusion matrix."""
    if clean_df is None or ov_df is None:
        clean_df, ov_df = ensure_splits()

    n_clean = len(clean_df)
    n_ov = len(ov_df)
    clean_fold_arr = clean_df["fold"].to_numpy(dtype=np.int64)
    clean_y = clean_df["label"].to_numpy(dtype=np.int64)
    ov_fold_arr = ov_df["matched_fold"].to_numpy(dtype=np.int64)
    ov_y = ov_df["true_label"].to_numpy(dtype=np.int64)

    oof_clean_probs = np.zeros((n_clean, NUM_CLASSES), dtype=np.float32)
    oof_clean_logits = np.zeros((n_clean, NUM_CLASSES), dtype=np.float32)
    oof_ov_probs = np.zeros((n_ov, NUM_CLASSES), dtype=np.float32)
    oof_ov_rest_probs = np.zeros((n_ov, NUM_CLASSES), dtype=np.float32)
    has_rest = True

    fold_metrics_list: list[dict] = []
    for k in folds:
        fdir = experiment_dir / f"fold{k}"
        c_idx = np.where(clean_fold_arr == k)[0]
        o_idx = np.where(ov_fold_arr == k)[0]

        cp = np.load(fdir / "val_clean_probs_tta8.npy")
        cl = np.load(fdir / "val_clean_logits_tta8.npy")
        op = np.load(fdir / "val_overexposed_probs_tta8.npy")
        if len(cp) != len(c_idx) or len(op) != len(o_idx):
            raise ValueError(f"Fold {k} OOF size mismatch in {experiment_dir}")

        oof_clean_probs[c_idx] = cp
        oof_clean_logits[c_idx] = cl
        oof_ov_probs[o_idx] = op

        rest_path = fdir / "val_overexposed_restored_probs_tta8.npy"
        if rest_path.exists():
            oof_ov_rest_probs[o_idx] = np.load(rest_path)
        else:
            has_rest = False

        if (fdir / "metrics.json").exists():
            fold_metrics_list.append(json_load(fdir / "metrics.json"))

    save_npy_atomic(oof_clean_probs, experiment_dir / "oof_clean_probs.npy")
    save_npy_atomic(oof_clean_logits, experiment_dir / "oof_clean_logits.npy")
    save_npy_atomic(oof_ov_probs, experiment_dir / "oof_overexposed_probs.npy")
    if has_rest:
        save_npy_atomic(oof_ov_rest_probs, experiment_dir / "oof_overexposed_restored_probs.npy")

    clean_m = compute_classification_metrics(clean_y, oof_clean_probs.argmax(axis=1), num_classes=NUM_CLASSES)
    ov_m = compute_classification_metrics(ov_y, oof_ov_probs.argmax(axis=1), num_classes=NUM_CLASSES)
    ov_rest_m = (
        compute_classification_metrics(ov_y, oof_ov_rest_probs.argmax(axis=1), num_classes=NUM_CLASSES)
        if has_rest
        else None
    )

    cm_df = pd.DataFrame(
        clean_m["confusion_matrix"],
        index=[f"true_{c}" for c in range(NUM_CLASSES)],
        columns=[f"pred_{c}" for c in range(NUM_CLASSES)],
    )
    cm_df.to_csv(experiment_dir / "oof_confusion_matrix.csv", lineterminator="\n")

    backbone_key = fold_metrics_list[0]["backbone_key"] if fold_metrics_list else ""
    loss_type = fold_metrics_list[0]["loss_type"] if fold_metrics_list else ""
    include_ov = bool(fold_metrics_list[0]["include_overexposed"]) if fold_metrics_list else False
    total_time = float(sum(m.get("train_time_sec", 0.0) for m in fold_metrics_list))

    summary = {
        "experiment_name": experiment_dir.name,
        "backbone_key": backbone_key,
        "loss_type": loss_type,
        "include_overexposed": include_ov,
        "n_clean_oof": int(n_clean),
        "n_overexposed_oof": int(n_ov),
        "clean_oof_weighted_f1": float(clean_m["weighted_f1"]),
        "clean_oof_macro_f1": float(clean_m["macro_f1"]),
        "clean_oof_accuracy": float(clean_m["accuracy"]),
        "clean_oof_per_class_f1": clean_m["per_class_f1"],
        "clean_oof_confusion_matrix": clean_m["confusion_matrix"],
        "overexposed_oof_weighted_f1": float(ov_m["weighted_f1"]),
        "overexposed_oof_macro_f1": float(ov_m["macro_f1"]),
        "overexposed_oof_accuracy": float(ov_m["accuracy"]),
        "overexposed_restored_oof_weighted_f1": float(ov_rest_m["weighted_f1"]) if ov_rest_m else math.nan,
        "fold_clean_wf1": [float(m["clean_val_wf1_tta8"]) for m in sorted(fold_metrics_list, key=lambda x: x["fold"])],
        "total_train_time_sec": round(total_time, 1),
    }
    write_json_atomic(summary, experiment_dir / "oof_metrics.json")
    return summary
