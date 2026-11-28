"""Loss functions, label smoothing, weighted Mixup, Focal loss, and KD distillation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from model.overnight import NUM_CLASSES


def make_soft_targets(
    y: torch.Tensor,
    num_classes: int = NUM_CLASSES,
    label_smoothing: float = 0.08,
) -> torch.Tensor:
    """Create label-smoothed one-hot probability targets ``(B, C)``."""
    smooth = float(label_smoothing)
    off = smooth / float(num_classes)
    on = 1.0 - smooth + off
    targets = torch.full((y.size(0), num_classes), off, device=y.device, dtype=torch.float32)
    targets.scatter_(1, y.unsqueeze(1), on)
    return targets


def apply_mixup(
    x: torch.Tensor,
    y_soft: torch.Tensor,
    sample_weights: torch.Tensor,
    alpha: float = 0.3,
    p: float = 0.5,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply batch Mixup with probability ``p`` while linearly mixing soft targets and weights."""
    rand_val = rng.random() if rng is not None else float(torch.rand(()).item())
    if alpha <= 0.0 or rand_val >= p:
        return x, y_soft, sample_weights

    lam = float(rng.beta(alpha, alpha)) if rng is not None else float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)
    x_mix = lam * x + (1.0 - lam) * x[perm]
    y_mix = lam * y_soft + (1.0 - lam) * y_soft[perm]
    w_mix = lam * sample_weights + (1.0 - lam) * sample_weights[perm]
    return x_mix, y_mix, w_mix


def _weighted_reduce(per_sample: torch.Tensor, sample_weights: torch.Tensor | None) -> torch.Tensor:
    if sample_weights is None:
        return per_sample.mean()
    w = sample_weights.to(per_sample.dtype)
    return (per_sample * w).sum() / w.sum().clamp(min=1e-6)


def soft_target_ce_loss(
    logits: torch.Tensor,
    y_soft: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample-weighted soft-target cross-entropy loss."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    per_sample = -(y_soft.float() * log_probs).sum(dim=-1)
    return _weighted_reduce(per_sample, sample_weights)


def soft_target_focal_loss(
    logits: torch.Tensor,
    y_soft: torch.Tensor,
    gamma: float = 1.75,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample-weighted soft-target multi-class Focal loss."""
    logits_f = logits.float()
    log_probs = F.log_softmax(logits_f, dim=-1)
    probs = log_probs.exp()
    focal_weight = (1.0 - probs).clamp(min=1e-6).pow(float(gamma))
    per_sample = -(y_soft.float() * focal_weight * log_probs).sum(dim=-1)
    return _weighted_reduce(per_sample, sample_weights)


def kd_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    y_soft: torch.Tensor,
    temperature: float = 3.0,
    alpha_kd: float = 0.5,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combine soft-target CE with temperature-scaled KL divergence from teacher logits."""
    ce = soft_target_ce_loss(student_logits, y_soft, sample_weights=sample_weights)
    temp = float(temperature)
    s_log_probs = F.log_softmax(student_logits.float() / temp, dim=-1)
    t_probs = F.softmax(teacher_logits.float() / temp, dim=-1)
    per_sample_kl = F.kl_div(s_log_probs, t_probs, reduction="none").sum(dim=-1) * (temp * temp)
    kd = _weighted_reduce(per_sample_kl, sample_weights)
    return (1.0 - float(alpha_kd)) * ce + float(alpha_kd) * kd
