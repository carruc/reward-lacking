"""Backbone registry, stage-1 freezing, and Layer-Wise Learning Rate Decay (LLRD)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from model.overnight import HF_CACHE, NUM_CLASSES

# Must configure HF cache paths BEFORE importing timm/huggingface_hub so HF_HUB_CACHE binds correctly.
if not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = str(HF_CACHE)
if not os.environ.get("HF_HUB_CACHE"):
    os.environ["HF_HUB_CACHE"] = str(Path(os.environ["HF_HOME"]) / "hub")

import timm
import torch
import torch.nn as nn


@dataclass(frozen=True)
class BackboneSpec:
    """Architecture configuration and fine-tuning defaults for an overnight backbone."""

    key: str
    timm_name: str
    img_size: int
    pass_img_size: bool
    batch_size: int
    grad_accum: int
    channels_last: bool
    drop_path_rate: float
    drop_rate: float
    stage1_epochs: int
    stage1_lr: float
    stage2_epochs: int
    stage2_warmup: int
    patience: int
    base_lr: float
    llrd: float
    weight_decay: float
    head_prefixes: tuple[str, ...]
    num_layers: int


BACKBONES: dict[str, BackboneSpec] = {
    "convnext_large": BackboneSpec(
        key="convnext_large",
        timm_name="convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320",
        img_size=256,
        pass_img_size=False,
        batch_size=16,
        grad_accum=2,
        channels_last=True,
        drop_path_rate=0.2,
        drop_rate=0.2,
        stage1_epochs=3,
        stage1_lr=1e-3,
        stage2_epochs=15,
        stage2_warmup=2,
        patience=5,
        base_lr=1.5e-4,
        llrd=0.80,
        weight_decay=5e-2,
        head_prefixes=("head.fc.", "head.pre_logits."),
        num_layers=13,
    ),
    "swin_large": BackboneSpec(
        key="swin_large",
        timm_name="swin_large_patch4_window7_224.ms_in22k_ft_in1k",
        img_size=224,
        pass_img_size=True,
        batch_size=16,
        grad_accum=2,
        channels_last=False,
        drop_path_rate=0.2,
        drop_rate=0.2,
        stage1_epochs=3,
        stage1_lr=1e-3,
        stage2_epochs=15,
        stage2_warmup=2,
        patience=5,
        base_lr=1.5e-4,
        llrd=0.80,
        weight_decay=5e-2,
        head_prefixes=("head.fc.",),
        num_layers=13,
    ),
    "dinov2_vitl14": BackboneSpec(
        key="dinov2_vitl14",
        timm_name="vit_large_patch14_reg4_dinov2.lvd142m",
        img_size=224,
        pass_img_size=True,
        batch_size=16,
        grad_accum=2,
        channels_last=False,
        drop_path_rate=0.2,
        drop_rate=0.2,
        stage1_epochs=3,
        stage1_lr=1e-3,
        stage2_epochs=15,
        stage2_warmup=2,
        patience=5,
        base_lr=1.0e-4,
        llrd=0.85,
        weight_decay=5e-2,
        head_prefixes=("head.",),
        num_layers=25,
    ),
    "eva02_large": BackboneSpec(
        key="eva02_large",
        timm_name="eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
        img_size=224,
        pass_img_size=True,
        batch_size=16,
        grad_accum=2,
        channels_last=False,
        drop_path_rate=0.2,
        drop_rate=0.2,
        stage1_epochs=3,
        stage1_lr=1e-3,
        stage2_epochs=15,
        stage2_warmup=2,
        patience=5,
        base_lr=1.0e-4,
        llrd=0.85,
        weight_decay=5e-2,
        head_prefixes=("head.",),
        num_layers=25,
    ),
    "convnext_large_320": BackboneSpec(
        key="convnext_large_320",
        timm_name="convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320",
        img_size=320,
        pass_img_size=False,
        batch_size=16,
        grad_accum=2,
        channels_last=True,
        drop_path_rate=0.2,
        drop_rate=0.2,
        stage1_epochs=3,
        stage1_lr=1e-3,
        stage2_epochs=16,
        stage2_warmup=2,
        patience=5,
        base_lr=1.5e-4,
        llrd=0.80,
        weight_decay=5e-2,
        head_prefixes=("head.fc.", "head.pre_logits."),
        num_layers=13,
    ),
    "dinov2_vitl14_336": BackboneSpec(
        key="dinov2_vitl14_336",
        timm_name="vit_large_patch14_reg4_dinov2.lvd142m",
        img_size=336,
        pass_img_size=True,
        batch_size=16,
        grad_accum=2,
        channels_last=False,
        drop_path_rate=0.2,
        drop_rate=0.2,
        stage1_epochs=3,
        stage1_lr=1e-3,
        stage2_epochs=16,
        stage2_warmup=2,
        patience=5,
        base_lr=1.0e-4,
        llrd=0.85,
        weight_decay=5e-2,
        head_prefixes=("head.",),
        num_layers=25,
    ),
    "eva02_large_336": BackboneSpec(
        key="eva02_large_336",
        timm_name="eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
        img_size=336,
        pass_img_size=True,
        batch_size=16,
        grad_accum=2,
        channels_last=False,
        drop_path_rate=0.2,
        drop_rate=0.2,
        stage1_epochs=3,
        stage1_lr=1e-3,
        stage2_epochs=16,
        stage2_warmup=2,
        patience=5,
        base_lr=1.0e-4,
        llrd=0.85,
        weight_decay=5e-2,
        head_prefixes=("head.",),
        num_layers=25,
    ),
    "swin_large_384": BackboneSpec(
        key="swin_large_384",
        timm_name="swin_large_patch4_window12_384.ms_in22k_ft_in1k",
        img_size=384,
        pass_img_size=True,
        batch_size=16,
        grad_accum=2,
        channels_last=False,
        drop_path_rate=0.2,
        drop_rate=0.2,
        stage1_epochs=3,
        stage1_lr=1e-3,
        stage2_epochs=16,
        stage2_warmup=2,
        patience=5,
        base_lr=1.5e-4,
        llrd=0.80,
        weight_decay=5e-2,
        head_prefixes=("head.fc.",),
        num_layers=13,
    ),
    "convnextv2_large_320": BackboneSpec(
        key="convnextv2_large_320",
        timm_name="convnextv2_large.fcmae_ft_in22k_in1k_384",
        img_size=320,
        pass_img_size=False,
        batch_size=16,
        grad_accum=2,
        channels_last=True,
        drop_path_rate=0.2,
        drop_rate=0.2,
        stage1_epochs=3,
        stage1_lr=1e-3,
        stage2_epochs=16,
        stage2_warmup=2,
        patience=5,
        base_lr=1.5e-4,
        llrd=0.80,
        weight_decay=5e-2,
        head_prefixes=("head.fc.",),
        num_layers=13,
    ),
}

BASELINE_BACKBONE_ORDER: tuple[str, ...] = (
    "convnext_large",
    "swin_large",
    "dinov2_vitl14",
    "eva02_large",
)

FULLRES_BACKBONE_ORDER: tuple[str, ...] = (
    "convnext_large_320",
    "dinov2_vitl14_336",
    "eva02_large_336",
    "swin_large_384",
    "convnextv2_large_320",
)

_NO_DECAY_SUBSTRINGS = (
    "pos_embed",
    "cls_token",
    "reg_token",
    "relative_position_bias_table",
    ".gamma",
    ".ls1.",
    ".ls2.",
)


def configure_hf_cache(cache_dir: Path = HF_CACHE, create: bool = False) -> Path:
    """Ensure ``HF_HOME`` points inside the workspace cache directory."""
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"])
    if create:
        cache_dir.mkdir(parents=True, exist_ok=True)
    if create or cache_dir.exists():
        os.environ["HF_HOME"] = str(cache_dir)
    return cache_dir


def get_backbone_spec(key: str) -> BackboneSpec:
    """Return ``BackboneSpec`` for ``key``."""
    if key not in BACKBONES:
        raise ValueError(f"Unknown backbone '{key}'. Expected one of {tuple(BACKBONES)}.")
    return BACKBONES[key]


def select_amp_dtype(device: torch.device) -> torch.dtype:
    """Select native hardware bf16 on SM >= 8.0 (Ampere/Ada+), fp16 on Turing (T4), or fp32 on CPU."""
    if device.type != "cuda":
        return torch.float32
    idx = 0 if device.index is None else int(device.index)
    major, _minor = torch.cuda.get_device_capability(idx)
    if major >= 8 and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def auto_vram_schedule(spec: BackboneSpec, device: torch.device) -> tuple[int, int, bool]:
    """Select ``(batch_size, grad_accum, grad_checkpointing)`` keeping effective bs=32."""
    if device.type != "cuda":
        return spec.batch_size, spec.grad_accum, False
    idx = 0 if device.index is None else int(device.index)
    vram_gb = torch.cuda.get_device_properties(idx).total_memory / (1024**3)
    if vram_gb >= 60.0:
        return 32, 1, False
    if vram_gb >= 36.0:
        return 16, 2, False
    if vram_gb >= 20.0:
        return 16, 2, False
    if vram_gb >= 11.0:
        return 8, 4, True
    return 4, 8, True


def build_backbone(
    key: str,
    pretrained: bool = True,
    grad_checkpointing: bool = True,
) -> tuple[nn.Module, tuple[float, float, float], tuple[float, float, float]]:
    """Build a ``timm`` backbone and return ``(model, norm_mean, norm_std)``."""
    spec = get_backbone_spec(key)
    configure_hf_cache(create=pretrained)

    kwargs: dict = {
        "pretrained": pretrained,
        "num_classes": NUM_CLASSES,
        "drop_rate": spec.drop_rate,
        "drop_path_rate": spec.drop_path_rate,
    }
    if spec.pass_img_size:
        kwargs["img_size"] = spec.img_size

    model = timm.create_model(spec.timm_name, **kwargs)
    if grad_checkpointing and hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    if spec.channels_last:
        model = model.to(memory_format=torch.channels_last)

    data_cfg = timm.data.resolve_model_data_config(model)
    mean = tuple(float(v) for v in data_cfg["mean"])
    std = tuple(float(v) for v in data_cfg["std"])
    return model, (mean[0], mean[1], mean[2]), (std[0], std[1], std[2])


def _is_no_decay(name: str, param: torch.Tensor) -> bool:
    if param.ndim <= 1 or name.endswith(".bias"):
        return True
    return any(tok in name for tok in _NO_DECAY_SUBSTRINGS)


def _is_head_param(name: str, spec: BackboneSpec) -> bool:
    return any(name.startswith(prefix) for prefix in spec.head_prefixes)


def freeze_backbone_for_stage1(model: nn.Module, key: str) -> list[dict]:
    """Freeze backbone weights and return Stage-1 optimizer groups for the classifier head."""
    spec = get_backbone_spec(key)
    for param in model.parameters():
        param.requires_grad = False

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if _is_head_param(name, spec):
            param.requires_grad = True
            if _is_no_decay(name, param):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

    if not decay_params and not no_decay_params:
        raise RuntimeError(f"No Stage-1 head parameters matched prefixes {spec.head_prefixes} for '{key}'.")

    groups: list[dict] = []
    if decay_params:
        groups.append({"params": decay_params, "lr": spec.stage1_lr, "weight_decay": spec.weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "lr": spec.stage1_lr, "weight_decay": 0.0})
    return groups


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze every model parameter for Stage-2 full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True


def get_layer_id(param_name: str, key: str) -> tuple[int, int]:
    """Map parameter name to ``(layer_id, num_layers)`` for LLRD across all supported backbones."""
    spec = get_backbone_spec(key)
    num_layers = spec.num_layers

    if key in ("dinov2_vitl14", "eva02_large", "dinov2_vitl14_336", "eva02_large_336"):
        if param_name in ("cls_token", "reg_token", "pos_embed") or param_name.startswith(("patch_embed.", "rope.")):
            return 0, num_layers
        if param_name.startswith("blocks."):
            block_idx = int(param_name.split(".")[1])
            return block_idx + 1, num_layers
        if param_name.startswith(("norm.", "fc_norm.", "head.")):
            return num_layers, num_layers
        raise ValueError(f"Unmapped ViT/EVA parameter name '{param_name}' for '{key}'.")

    if key in ("convnext_large", "convnext_large_320", "convnextv2_large_320"):
        if param_name.startswith("stem."):
            return 0, num_layers
        if param_name.startswith("stages.0."):
            return 1, num_layers
        if param_name.startswith("stages.1."):
            return 2, num_layers
        if param_name.startswith("stages.2.downsample."):
            return 3, num_layers
        if param_name.startswith("stages.2.blocks."):
            block_idx = int(param_name.split(".")[3])
            return 3 + block_idx // 3, num_layers
        if param_name.startswith("stages.3."):
            return 12, num_layers
        if param_name.startswith("head."):
            return num_layers, num_layers
        raise ValueError(f"Unmapped ConvNeXt parameter name '{param_name}' for '{key}'.")

    if key in ("swin_large", "swin_large_384"):
        if param_name.startswith("patch_embed."):
            return 0, num_layers
        if param_name.startswith("layers.0."):
            return 1, num_layers
        if param_name.startswith("layers.1."):
            return 2, num_layers
        if param_name.startswith("layers.2.downsample."):
            return 3, num_layers
        if param_name.startswith("layers.2.blocks."):
            block_idx = int(param_name.split(".")[3])
            return 3 + block_idx // 2, num_layers
        if param_name.startswith("layers.3."):
            return 12, num_layers
        if param_name.startswith(("norm.", "head.")):
            return num_layers, num_layers
        raise ValueError(f"Unmapped Swin parameter name '{param_name}' for '{key}'.")

    raise ValueError(f"No LLRD layer mapping defined for backbone '{key}'.")


def build_llrd_param_groups(
    model: nn.Module,
    key: str,
    base_lr: float,
    llrd: float,
    weight_decay: float,
    head_lr_mult: float = 2.0,
) -> list[dict]:
    """Create non-empty AdamW parameter groups with monotonic LLRD and weight-decay exclusions."""
    spec = get_backbone_spec(key)
    grouped: dict[tuple[float, float], list[nn.Parameter]] = {}
    seen_ids: set[int] = set()
    trainable_total = 0

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        trainable_total += 1
        pid = id(param)
        if pid in seen_ids:
            raise AssertionError(f"Duplicate parameter encountered in LLRD grouping: {name}")
        seen_ids.add(pid)

        layer_id, num_layers = get_layer_id(name, key)
        if not (0 <= layer_id <= num_layers):
            raise AssertionError(f"Layer ID {layer_id} out of range [0, {num_layers}] for '{name}'.")

        lr = float(base_lr) * (float(llrd) ** (num_layers - layer_id))
        if layer_id == num_layers and _is_head_param(name, spec):
            lr *= float(head_lr_mult)
        wd = 0.0 if _is_no_decay(name, param) else float(weight_decay)

        grouped.setdefault((lr, wd), []).append(param)

    groups = [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1]))
        if params
    ]
    assigned = sum(len(g["params"]) for g in groups)
    if assigned != trainable_total or not groups:
        raise AssertionError(f"LLRD assigned {assigned} params out of {trainable_total} trainable params.")
    return groups
