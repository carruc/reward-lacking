"""Post-hoc internal checkpoint probe: inspect activations, gradients, spectra, and OOD drift."""

from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data.cleaning import DEFAULT_CLEAN_FOLDS, DEFAULT_TRAIN_DIR
from data.dataset import build_eval_transform as build_cnn_eval_transform
from data.dataset import preload_images
from diagnostics import ARTIFACTS_ROOT, NUM_CLASSES, PROBES_DIR, write_json_atomic
from diagnostics.external import compute_distribution_stats
from diagnostics.internal import (
    compute_activation_stats,
    compute_parameter_and_grad_stats,
    compute_representation_geometry,
    diagnose_internal_health,
    find_classifier_linear,
    select_probe_modules,
    _unwrap_tensor,
)
from model.cnn import ARCHITECTURES as CNN_ARCHS
from model.cnn import build_model as build_cnn_model
from model.dinov2 import DINOV2_VARIANTS, build_dinov2_eval_transform, build_dinov2_model
from model.overnight.backbones import BACKBONES as OVERNIGHT_BACKBONES
from model.overnight.backbones import build_backbone, configure_hf_cache, get_backbone_spec
from model.overnight.splits import DEFAULT_OVEREXPOSED_FOLDS
from model.overnight.transforms import build_eval_transform as build_overnight_eval_transform

ABLATIONS_ROOT = ARTIFACTS_ROOT / "ablations"
CKPTS_ROOT = ARTIFACTS_ROOT / "checkpoints"


def select_probe_device(
    requested: str = "auto",
    min_free_vram_gb: float = 2.5,
) -> tuple[torch.device, str]:
    """Select CPU or CUDA safely, falling back to CPU if free VRAM is below threshold."""
    req = (requested or "auto").lower().strip()
    if req == "cpu":
        return torch.device("cpu"), "requested cpu"

    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for probe, but torch.cuda.is_available() is False.")
        free_b, total_b = torch.cuda.mem_get_info()
        free_gb = free_b / (1024**3)
        if free_gb < 1.0:
            raise RuntimeError(
                f"CUDA explicitly requested, but only {free_gb:.2f} GB VRAM free "
                f"(total {total_b / (1024**3):.2f} GB)."
            )
        return torch.device("cuda"), f"cuda ({free_gb:.2f} GB free)"

    if req != "auto":
        raise ValueError(f"Invalid device '{requested}'. Expected 'auto', 'cpu', or 'cuda'.")

    if not torch.cuda.is_available():
        return torch.device("cpu"), "auto -> cpu (no CUDA)"

    try:
        free_b, total_b = torch.cuda.mem_get_info()
        free_gb = free_b / (1024**3)
        total_gb = total_b / (1024**3)
        if free_gb >= float(min_free_vram_gb):
            return torch.device("cuda"), f"auto -> cuda ({free_gb:.2f}/{total_gb:.2f} GB free)"
        msg = (
            f"auto -> cpu (only {free_gb:.2f}/{total_gb:.2f} GB CUDA VRAM free; "
            f"need >= {min_free_vram_gb:.2f} GB)"
        )
        print(f"[probe] {msg}", flush=True)
        return torch.device("cpu"), msg
    except Exception as err:
        return torch.device("cpu"), f"auto -> cpu ({err})"


def _find_metrics_for_checkpoint(ckpt_path: Path) -> Path | None:
    """Locate the sibling ablation/overnight ``metrics.json`` corresponding to ``ckpt_path``."""
    try:
        rel = ckpt_path.resolve().relative_to(CKPTS_ROOT.resolve())
    except ValueError:
        return None
    parts = rel.parts
    if len(parts) == 2:
        suite, fname = parts
        candidate = ABLATIONS_ROOT / suite / Path(fname).stem / "metrics.json"
        if candidate.exists():
            return candidate
    if len(parts) == 3:
        suite, exp_name, fname = parts
        stem = Path(fname).stem
        if "__fold" in stem:
            fold_str = "fold" + stem.rsplit("__fold", 1)[1]
            candidate = ARTIFACTS_ROOT / suite / exp_name / fold_str / "metrics.json"
            if candidate.exists():
                return candidate
    return None


def resolve_checkpoint_spec(target: str | Path) -> dict[str, Any]:
    """Resolve a catalog ``run_id`` or ``.pt`` checkpoint path into model-loading metadata."""
    target_str = str(target).strip()
    as_path = Path(target_str)

    if as_path.suffix == ".pt" or as_path.exists():
        ckpt_path = as_path if as_path.is_absolute() else (Path.cwd() / as_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
        metrics_path = _find_metrics_for_checkpoint(ckpt_path)
        metrics_data = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path else {}
        try:
            rel_ckpt = ckpt_path.resolve().relative_to(CKPTS_ROOT.resolve())
            parts = rel_ckpt.parts
            if len(parts) == 2:
                run_id = f"{parts[0]}/{Path(parts[1]).stem}"
            elif len(parts) == 3 and "__fold" in Path(parts[2]).stem:
                fold_tok = "fold" + Path(parts[2]).stem.rsplit("__fold", 1)[1]
                run_id = f"{parts[0]}/{parts[1]}/{fold_tok}"
            else:
                run_id = ckpt_path.stem
        except ValueError:
            run_id = ckpt_path.stem
    else:
        run_id = target_str
        parts = run_id.split("/")
        metrics_data = {}
        metrics_path = None
        if len(parts) == 2:
            suite, run_name = parts
            ckpt_path = CKPTS_ROOT / suite / f"{run_name}.pt"
            candidate_m = ABLATIONS_ROOT / suite / run_name / "metrics.json"
            if candidate_m.exists():
                metrics_path = candidate_m
                metrics_data = json.loads(candidate_m.read_text(encoding="utf-8"))
        elif len(parts) == 3:
            suite, exp_name, fold_dir = parts
            ckpt_path = CKPTS_ROOT / suite / exp_name / f"{exp_name}__{fold_dir}.pt"
            candidate_m = ARTIFACTS_ROOT / suite / exp_name / fold_dir / "metrics.json"
            if candidate_m.exists():
                metrics_path = candidate_m
                metrics_data = json.loads(candidate_m.read_text(encoding="utf-8"))
        else:
            raise ValueError(f"Unrecognized target '{target}'. Pass a run_id or a .pt path.")

        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found for '{run_id}' at {ckpt_path}")

    # Determine model family & hyperparameters
    if "backbone_key" in metrics_data:
        bkey = str(metrics_data["backbone_key"])
        return {
            "run_id": run_id,
            "probe_id": run_id.replace("/", "__"),
            "family": "overnight",
            "arch": bkey,
            "stage": metrics_data.get("loss_type", "ce"),
            "fold": int(metrics_data.get("fold", 0)),
            "ckpt_path": ckpt_path,
            "metrics_path": metrics_path,
            "metrics_data": metrics_data,
        }

    if "variant" in metrics_data or str(metrics_data.get("arch", "")).startswith("dinov2_"):
        variant = str(metrics_data.get("variant", "vitl14_reg"))
        return {
            "run_id": run_id,
            "probe_id": run_id.replace("/", "__"),
            "family": "dinov2_legacy",
            "arch": metrics_data.get("arch", f"dinov2_{variant}"),
            "variant": variant,
            "stage": str(metrics_data.get("stage", "stage3a_photo")),
            "fold": int(metrics_data.get("fold", 0)),
            "img_size": int(metrics_data.get("img_size", 224)),
            "unfreeze_blocks": int(metrics_data.get("unfreeze_blocks", 6)),
            "ckpt_path": ckpt_path,
            "metrics_path": metrics_path,
            "metrics_data": metrics_data,
        }

    # Parse from metrics_data or checkpoint filename
    arch = metrics_data.get("arch")
    stage = metrics_data.get("stage")
    fold = metrics_data.get("fold")
    dropout = float((metrics_data.get("hparams") or {}).get("dropout", 0.2))

    if not arch:
        stem = ckpt_path.stem
        if "__fold" in stem:
            exp_part, fold_part = stem.rsplit("__fold", 1)
            fold = int(fold_part) if fold_part.isdigit() else 0
            tokens = exp_part.split("__")
            if tokens[0] in OVERNIGHT_BACKBONES:
                return {
                    "run_id": run_id,
                    "probe_id": run_id.replace("/", "__"),
                    "family": "overnight",
                    "arch": tokens[0],
                    "stage": tokens[-1],
                    "fold": fold,
                    "ckpt_path": ckpt_path,
                    "metrics_path": metrics_path,
                    "metrics_data": metrics_data,
                }
            if tokens[0] in CNN_ARCHS and len(tokens) >= 3:
                arch = tokens[0]
                stage = tokens[2]
            elif tokens[0].startswith("dinov2_") and len(tokens) >= 3:
                variant = tokens[0].removeprefix("dinov2_")
                if variant in DINOV2_VARIANTS:
                    return {
                        "run_id": run_id,
                        "probe_id": run_id.replace("/", "__"),
                        "family": "dinov2_legacy",
                        "arch": tokens[0],
                        "variant": variant,
                        "stage": tokens[2],
                        "fold": fold,
                        "img_size": 224,
                        "unfreeze_blocks": int(DINOV2_VARIANTS[variant]["default_unfreeze"]),
                        "ckpt_path": ckpt_path,
                        "metrics_path": metrics_path,
                        "metrics_data": metrics_data,
                    }

    if arch not in CNN_ARCHS:
        raise ValueError(f"Could not infer supported architecture for '{target}' (got arch={arch}).")

    return {
        "run_id": run_id,
        "probe_id": run_id.replace("/", "__"),
        "family": "cnn",
        "arch": str(arch),
        "stage": str(stage or "stage0_clean"),
        "fold": int(fold or 0),
        "dropout": dropout,
        "ckpt_path": ckpt_path,
        "metrics_path": metrics_path,
        "metrics_data": metrics_data,
    }


def _load_model_and_transform(spec: dict[str, Any]) -> tuple[torch.nn.Module, Any, int, bool]:
    """Instantiate model offline (``pretrained=False``), load state_dict, and build eval transform."""
    configure_hf_cache(create=False)
    family = spec["family"]
    channels_last = False

    if family == "overnight":
        bkey = spec["arch"]
        bspec = get_backbone_spec(bkey)
        model, mean, std = build_backbone(bkey, pretrained=False, grad_checkpointing=False)
        eval_tfm = build_overnight_eval_transform(bspec.img_size, mean=mean, std=std, restore_mode=None)
        img_size = int(bspec.img_size)
        channels_last = bool(bspec.channels_last)
    elif family == "dinov2_legacy":
        img_size = int(spec.get("img_size", 224))
        model = build_dinov2_model(
            variant=spec["variant"],
            num_classes=NUM_CLASSES,
            pretrained=False,
            img_size=img_size,
            unfreeze_blocks=int(spec.get("unfreeze_blocks", 6)),
            grad_checkpointing=False,
        )
        eval_tfm = build_dinov2_eval_transform(stage=spec.get("stage"), img_size=img_size)
    else:
        img_size = 256
        model = build_cnn_model(
            arch=spec["arch"],
            num_classes=NUM_CLASSES,
            pretrained=False,
            dropout=float(spec.get("dropout", 0.2)),
        )
        eval_tfm = build_cnn_eval_transform(spec["stage"])

    state = torch.load(spec["ckpt_path"], map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if any(str(k).startswith("module.") for k in state.keys()):
        state = {str(k).removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model, eval_tfm, img_size, channels_last


def build_probe_batch(
    fold: int = 0,
    per_class: int = 2,
    split: str = "clean",
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Build a deterministic stratified probe batch of ``per_class`` images per class from val fold."""
    rng = np.random.default_rng(seed)
    per_class = max(1, int(per_class))

    if split == "clean":
        df = pd.read_csv(DEFAULT_CLEAN_FOLDS)
        fold_df = df[df["fold"] == int(fold)]
        id_col, label_col = "id", "label"
    elif split == "overexposed":
        df = pd.read_csv(DEFAULT_OVEREXPOSED_FOLDS)
        fold_df = df[df["matched_fold"] == int(fold)]
        id_col, label_col = "id", "true_label"
    else:
        raise ValueError(f"Unknown probe split '{split}'. Expected 'clean' or 'overexposed'.")

    chosen_ids: list[str] = []
    chosen_labels: list[int] = []
    for cls in range(NUM_CLASSES):
        sub = fold_df[fold_df[label_col] == cls]
        if len(sub) < per_class:
            # Rare class fallback across all folds if that fold lacks enough overexposed examples
            sub = df[df[label_col] == cls]
        if len(sub) == 0:
            continue
        ids = sub[id_col].astype(str).tolist()
        take = min(per_class, len(ids))
        pick_idx = sorted(rng.choice(len(ids), size=take, replace=False).tolist())
        for idx in pick_idx:
            chosen_ids.append(ids[idx])
            chosen_labels.append(cls)

    images = preload_images(chosen_ids, DEFAULT_TRAIN_DIR)
    labels = torch.tensor(chosen_labels, dtype=torch.long)
    return images, labels, chosen_ids


def _apply_transform_batch(images_uint8: torch.Tensor, eval_tfm: Any) -> torch.Tensor:
    return torch.stack([eval_tfm(images_uint8[i]) for i in range(images_uint8.shape[0])], dim=0)


def probe_checkpoint(
    target: str | Path,
    device: str = "auto",
    per_class: int = 2,
    compare_overexposed: bool = True,
    out_dir: Path = PROBES_DIR,
) -> dict[str, Any]:
    """Run forward+backward internal diagnostics on a saved checkpoint and persist JSON."""
    t0 = time.perf_counter()
    spec = resolve_checkpoint_spec(target)
    torch_device, device_note = select_probe_device(device)
    model, eval_tfm, img_size, channels_last = _load_model_and_transform(spec)

    if torch_device.type == "cpu" and channels_last:
        model = model.to(memory_format=torch.contiguous_format)
        channels_last = False

    model = model.to(torch_device)
    model.eval()
    model.zero_grad(set_to_none=True)

    probe_modules = select_probe_modules(model, max_modules=24)
    prelogits_target = find_classifier_linear(model)

    acts_store: dict[str, dict[str, Any]] = {}
    prelogits_store: list[torch.Tensor] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []
    capture_mode = "clean"

    for depth_idx, (name, mod) in enumerate(probe_modules):
        def _make_hook(layer_name: str, d_idx: int):
            def _hook(_m: torch.nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
                tensor = _unwrap_tensor(out)
                if tensor is None or tensor.numel() == 0:
                    return
                stats = compute_activation_stats(tensor, hist_bins=16, include_channel_means=True)
                stats["name"] = layer_name
                stats["depth_idx"] = d_idx
                acts_store[f"{capture_mode}::{layer_name}"] = stats
            return _hook

        handles.append(mod.register_forward_hook(_make_hook(name, depth_idx)))

    if prelogits_target is not None:
        def _prelogits_hook(_m: torch.nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
            if capture_mode != "clean" or not inp:
                return
            t = _unwrap_tensor(inp[0])
            if t is not None and t.numel() > 0:
                prelogits_store.append(t.detach().to(torch.float32).cpu())

        handles.append(prelogits_target[1].register_forward_hook(_prelogits_hook))

    try:
        # Pass 1: Clean stratified probe batch (forward + backward)
        clean_imgs, clean_labels, clean_ids = build_probe_batch(
            fold=spec["fold"], per_class=per_class, split="clean"
        )
        x_clean = _apply_transform_batch(clean_imgs, eval_tfm).to(torch_device)
        if channels_last:
            x_clean = x_clean.contiguous(memory_format=torch.channels_last)
        y_clean = clean_labels.to(torch_device)

        capture_mode = "clean"
        with torch.enable_grad():
            logits_clean = model(x_clean).float()
            loss_clean = F.cross_entropy(logits_clean, y_clean)
            loss_clean.backward()

        probs_clean = torch.softmax(logits_clean.detach(), dim=1).cpu().numpy()
        y_clean_np = clean_labels.numpy()
        clean_pred = probs_clean.argmax(axis=1)
        clean_acc = float(np.mean(clean_pred == y_clean_np))
        clean_dist = compute_distribution_stats(probs_clean, logits=logits_clean.detach().cpu().numpy())

        param_grad = compute_parameter_and_grad_stats(model, include_spectral=True, hist_bins=16)

        rep_geom = (
            compute_representation_geometry(prelogits_store[-1], labels=clean_labels)
            if prelogits_store
            else {}
        )

        # Clean activation rows (keep channel_means separately for drift computation)
        clean_ch_means: dict[str, np.ndarray | None] = {}
        clean_acts: list[dict[str, Any]] = []
        for _d_idx, (name, _mod) in enumerate(probe_modules):
            raw = acts_store.get(f"clean::{name}")
            if raw is None:
                continue
            clean_ch_means[name] = raw.pop("_channel_means", None)
            clean_acts.append(raw)

        # Pass 2: Overexposed probe batch (forward only, compare activation drift)
        ov_summary: dict[str, Any] | None = None
        drift_rows: list[dict[str, Any]] = []
        if compare_overexposed:
            ov_imgs, ov_labels, _ov_ids = build_probe_batch(
                fold=spec["fold"], per_class=per_class, split="overexposed"
            )
            x_ov = _apply_transform_batch(ov_imgs, eval_tfm).to(torch_device)
            if channels_last:
                x_ov = x_ov.contiguous(memory_format=torch.channels_last)
            y_ov = ov_labels.to(torch_device)

            capture_mode = "ov"
            with torch.no_grad():
                logits_ov = model(x_ov).float()
                loss_ov = F.cross_entropy(logits_ov, y_ov)

            probs_ov = torch.softmax(logits_ov, dim=1).cpu().numpy()
            ov_acc = float(np.mean(probs_ov.argmax(axis=1) == ov_labels.numpy()))
            ov_dist = compute_distribution_stats(probs_ov, logits=logits_ov.cpu().numpy())
            ov_summary = {
                "n_samples": int(len(ov_labels)),
                "loss": round(float(loss_ov.item()), 6),
                "accuracy": round(ov_acc, 6),
                "mean_confidence": ov_dist["confidence"]["mean"],
                "mean_entropy": ov_dist["entropy"]["mean"],
            }

            for c_act in clean_acts:
                name = c_act["name"]
                ov_raw = acts_store.get(f"ov::{name}")
                if ov_raw is None:
                    continue
                ov_cm = ov_raw.pop("_channel_means", None)
                c_cm = clean_ch_means.get(name)

                c_std = max(float(c_act.get("std") or 0.0), 1e-6)
                if c_cm is not None and ov_cm is not None and len(c_cm) == len(ov_cm):
                    mean_shift = float(np.sqrt(np.mean((ov_cm - c_cm) ** 2)) / c_std)
                    n_c = float(np.linalg.norm(c_cm))
                    n_o = float(np.linalg.norm(ov_cm))
                    if n_c > 1e-8 and n_o > 1e-8:
                        cos_sim = float(np.dot(c_cm, ov_cm) / (n_c * n_o))
                        cos_dist = max(0.0, 1.0 - cos_sim)
                    else:
                        cos_dist = None
                else:
                    mean_shift = abs(float(ov_raw.get("mean") or 0.0) - float(c_act.get("mean") or 0.0)) / c_std
                    cos_dist = None

                std_ratio = float(ov_raw.get("std") or 0.0) / c_std
                dead_delta = float(ov_raw.get("dead_frac") or 0.0) - float(c_act.get("dead_frac") or 0.0)
                drift_rows.append(
                    {
                        "name": name,
                        "depth_idx": c_act["depth_idx"],
                        "mean_shift": round(mean_shift, 5),
                        "std_ratio": round(std_ratio, 5),
                        "channel_cosine_dist": None if cos_dist is None else round(cos_dist, 6),
                        "dead_frac_delta": round(dead_delta, 6),
                        "ov_mean": ov_raw.get("mean"),
                        "ov_std": ov_raw.get("std"),
                    }
                )
    finally:
        for h in handles:
            h.remove()
        handles.clear()
        model.zero_grad(set_to_none=True)

    payload: dict[str, Any] = {
        "probe_id": spec["probe_id"],
        "run_id": spec["run_id"],
        "family": spec["family"],
        "arch": spec["arch"],
        "stage": spec["stage"],
        "fold": spec["fold"],
        "img_size": img_size,
        "ckpt_path": str(spec["ckpt_path"]),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(torch_device),
        "device_note": device_note,
        "probe_time_sec": round(time.perf_counter() - t0, 2),
        "clean_probe": {
            "n_samples": int(len(clean_labels)),
            "sample_ids": clean_ids,
            "loss": round(float(loss_clean.item()), 6),
            "accuracy": round(clean_acc, 6),
            "mean_confidence": clean_dist["confidence"]["mean"],
            "mean_entropy": clean_dist["entropy"]["mean"],
        },
        "overexposed_probe": ov_summary,
        "param_summary": param_grad["summary"],
        "layers": param_grad["layers"],
        "activations": clean_acts,
        "representation": rep_geom,
        "overexposed_drift": drift_rows,
    }
    payload["health_findings"] = diagnose_internal_health(payload)

    out_path = Path(out_dir) / f"{spec['probe_id']}.json"
    write_json_atomic(payload, out_path, compact=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for post-hoc checkpoint probing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "targets",
        nargs="+",
        help="One or more catalog run_ids or .pt checkpoint paths.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--no-overexposed", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=PROBES_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``uv run probe-checkpoint``."""
    args = parse_args(argv)
    for tgt in args.targets:
        res = probe_checkpoint(
            target=tgt,
            device=args.device,
            per_class=args.per_class,
            compare_overexposed=not args.no_overexposed,
            out_dir=args.out_dir,
        )
        print(
            f"[probe] {res['probe_id']} | dev={res['device']} | "
            f"clean_acc={res['clean_probe']['accuracy']:.3f} | "
            f"eff_rank={res['representation'].get('effective_rank')} | "
            f"findings={len(res['health_findings'])} ({res['probe_time_sec']:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
