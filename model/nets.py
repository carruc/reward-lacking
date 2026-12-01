"""Classifiers: A01 RGB backbone + linear head; A02 the same plus a small morphology branch with learnable late fusion.

A02: logits = head_rgb(dropout(f_rgb)) + alpha * head_aux(mlp(normalise(features))), with a learnable scalar alpha initialised at
``alpha_init``. Feature normalisation statistics are buffers set from the TRAINING fold only (``set_feature_stats``) and are saved
with the checkpoint. With alpha = 0 the model reduces exactly to A01's architecture.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
from timm.optim._param_groups import param_groups_layer_decay

NUM_CLASSES = 10


def create_backbone(name: str, pretrained: bool = True, drop_path: float = 0.1, img_size: int | None = None) -> nn.Module:
    """timm backbone returning pooled features (num_classes=0). ViT-style models get ``img_size`` (pos-embed resampling)."""
    kwargs = dict(pretrained=pretrained, num_classes=0, drop_path_rate=drop_path)
    if img_size and any(k in name for k in ("vit", "eva", "swin", "deit", "beit")):
        kwargs["img_size"] = img_size
    return timm.create_model(name, **kwargs)


class Classifier(nn.Module):
    def __init__(self, backbone: nn.Module, n_aux: int = 0, aux_hidden: int = 64, aux_dropout: float = 0.2,
                 head_dropout: float = 0.2, alpha_init: float = 0.1):
        super().__init__()
        self.backbone = backbone
        d = backbone.num_features
        self.drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(d, NUM_CLASSES)
        self.n_aux = n_aux
        if n_aux:
            self.register_buffer("aux_mean", torch.zeros(n_aux))
            self.register_buffer("aux_std", torch.ones(n_aux))
            self.aux = nn.Sequential(nn.Linear(n_aux, aux_hidden), nn.GELU(), nn.Dropout(aux_dropout),
                                     nn.Linear(aux_hidden, aux_hidden), nn.GELU(), nn.Dropout(aux_dropout))
            self.aux_head = nn.Linear(aux_hidden, NUM_CLASSES)
            self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    @torch.no_grad()
    def set_feature_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.aux_mean.copy_(mean)
        self.aux_std.copy_(std.clamp_min(1e-6))

    def forward(self, x: torch.Tensor, aux: torch.Tensor | None = None, return_features: bool = False):
        f = self.backbone(x)
        logits = self.head(self.drop(f))
        if self.n_aux:
            a = ((aux - self.aux_mean) / self.aux_std).clamp(-8, 8)
            logits = logits + self.alpha * self.aux_head(self.aux(a))
        return (logits, f) if return_features else logits


def param_groups(model: Classifier, weight_decay: float, layer_decay: float) -> list[dict]:
    """Layer-wise LR decay groups for the backbone (timm), full LR for heads/aux branch; no decay on 1-D params."""
    groups = param_groups_layer_decay(model.backbone, weight_decay=weight_decay, layer_decay=layer_decay,
                                      no_weight_decay_list=getattr(model.backbone, "no_weight_decay", lambda: set())())
    rest = [(n, p) for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    groups.append({"params": [p for n, p in rest if p.ndim > 1], "weight_decay": weight_decay, "lr_scale": 1.0})
    groups.append({"params": [p for n, p in rest if p.ndim <= 1], "weight_decay": 0.0, "lr_scale": 1.0})
    return [g for g in groups if g["params"]]
