"""Internal PyTorch model diagnostics: activation hooks, gradient flow, parameter spectra, and live monitor."""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from diagnostics import append_jsonl


def _unwrap_tensor(output: Any) -> torch.Tensor | None:
    """Extract the primary tensor from a module output (handles tuples/lists)."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            found = _unwrap_tensor(item)
            if found is not None:
                return found
    return None


def _subsample_flat(flat: torch.Tensor, max_elems: int = 100_000) -> torch.Tensor:
    n = flat.numel()
    if n <= max_elems:
        return flat
    step = max(1, n // max_elems)
    return flat[::step][:max_elems]


def _channel_axis(tensor: torch.Tensor) -> int | None:
    """Infer the feature-channel dimension for 2D ``(B, C)``, 3D ``(B, N, C)``, or 4D tensors."""
    if tensor.ndim == 2:
        return 1
    if tensor.ndim == 3:
        return -1
    if tensor.ndim == 4:
        _, d1, d2, d3 = tensor.shape
        # CNN NCHW usually has H==W at dims (2, 3); Swin NHWC usually has H==W at dims (1, 2).
        if d2 == d3 and d1 != d2:
            return 1
        if d1 == d2 and d3 != d2:
            return -1
        return 1
    return None


def _uniform_sample_indices(n: int, k: int) -> list[int]:
    if n <= k:
        return list(range(n))
    if k <= 1:
        return [0]
    raw = [int(round(i * (n - 1) / (k - 1))) for i in range(k)]
    seen: list[int] = []
    for idx in raw:
        if idx not in seen:
            seen.append(idx)
    return seen


def select_probe_modules(model: nn.Module, max_modules: int = 24) -> list[tuple[str, nn.Module]]:
    """Select an ordered, representative sequence of modules across depth for activation probing."""
    named = dict(model.named_modules())
    selected: OrderedDict[str, nn.Module] = OrderedDict()

    def _add(name: str) -> None:
        if name in named and name not in selected:
            selected[name] = named[name]

    # 1. timm ConvNeXt / ConvNeXtV2
    if hasattr(model, "stem") and hasattr(model, "stages"):
        _add("stem")
        stages = getattr(model, "stages", [])
        for si, stage in enumerate(stages):
            blocks = getattr(stage, "blocks", None)
            if isinstance(blocks, (nn.Sequential, nn.ModuleList)) and len(blocks) > 0:
                pick = _uniform_sample_indices(len(blocks), 3 if len(blocks) >= 6 else len(blocks))
                for bi in pick:
                    _add(f"stages.{si}.blocks.{bi}")
            else:
                _add(f"stages.{si}")
        _add("head.pre_logits")
        _add("head.fc")
        _add("head")

    # 2. timm Swin Transformer
    elif hasattr(model, "patch_embed") and hasattr(model, "layers"):
        _add("patch_embed")
        layers = getattr(model, "layers", [])
        for li, layer in enumerate(layers):
            blocks = getattr(layer, "blocks", None)
            if isinstance(blocks, (nn.Sequential, nn.ModuleList)) and len(blocks) > 0:
                pick = _uniform_sample_indices(len(blocks), 3 if len(blocks) >= 6 else len(blocks))
                for bi in pick:
                    _add(f"layers.{li}.blocks.{bi}")
            else:
                _add(f"layers.{li}")
        _add("norm")
        _add("head.fc")
        _add("head")

    # 3. timm VisionTransformer / DINOv2 / EVA-02
    elif hasattr(model, "patch_embed") and hasattr(model, "blocks"):
        _add("patch_embed")
        blocks = getattr(model, "blocks", [])
        n_blk = len(blocks) if hasattr(blocks, "__len__") else 0
        for bi in _uniform_sample_indices(n_blk, min(12, max(1, max_modules - 4))):
            _add(f"blocks.{bi}")
        _add("norm")
        _add("fc_norm")
        _add("head")

    # 4. torchvision ResNet
    elif hasattr(model, "layer1") and hasattr(model, "fc"):
        for nm in ("conv1", "relu", "maxpool"):
            _add(nm)
        for li in range(1, 5):
            layer = getattr(model, f"layer{li}", None)
            if isinstance(layer, nn.Sequential) and len(layer) > 0:
                for bi in _uniform_sample_indices(len(layer), 2):
                    _add(f"layer{li}.{bi}")
        _add("avgpool")
        _add("fc")

    # 5. torchvision DenseNet
    elif hasattr(model, "features") and hasattr(model, "classifier") and "features.denseblock1" in named:
        for nm in (
            "features.conv0",
            "features.denseblock1",
            "features.transition1",
            "features.denseblock2",
            "features.transition2",
            "features.denseblock3",
            "features.transition3",
            "features.denseblock4",
            "features.norm5",
            "classifier",
        ):
            _add(nm)

    # 6. torchvision EfficientNetV2 / ConvNeXt
    elif hasattr(model, "features") and isinstance(getattr(model, "features", None), nn.Sequential):
        feats = model.features
        for i in _uniform_sample_indices(len(feats), min(len(feats), max_modules - 2)):
            _add(f"features.{i}")
        _add("avgpool")
        _add("classifier")

    # 7. Generic fallback for custom / synthetic modules
    if not selected:
        candidates = [
            (name, mod)
            for name, mod in model.named_modules()
            if name
            and len(list(mod.children())) == 0
            and isinstance(
                mod,
                (
                    nn.Conv2d,
                    nn.Linear,
                    nn.BatchNorm2d,
                    nn.LayerNorm,
                    nn.ReLU,
                    nn.GELU,
                    nn.SiLU,
                    nn.AdaptiveAvgPool2d,
                ),
            )
        ]
        if not candidates:
            candidates = [(name, mod) for name, mod in model.named_children()]
        for idx in _uniform_sample_indices(len(candidates), max_modules):
            nm, mod = candidates[idx]
            selected[nm] = mod

    items = list(selected.items())
    if len(items) > max_modules:
        keep_idx = _uniform_sample_indices(len(items), max_modules)
        items = [items[i] for i in keep_idx]
    return items


def find_classifier_linear(model: nn.Module) -> tuple[str, nn.Module] | None:
    """Locate the final ``nn.Linear`` classification layer to capture pre-logits inputs."""
    last: tuple[str, nn.Module] | None = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            last = (name, mod)
    return last


def compute_activation_stats(
    tensor: torch.Tensor,
    hist_bins: int = 16,
    include_channel_means: bool = False,
) -> dict[str, Any]:
    """Compute detached activation summary statistics, dead units/channels, kurtosis, and histogram."""
    with torch.no_grad():
        x = tensor.detach().to(torch.float32)
        shape = [int(s) for s in x.shape]
        numel = int(x.numel())
        if numel == 0:
            return {"shape": shape, "numel": 0, "finite_frac": 1.0}

        finite_mask = torch.isfinite(x)
        finite_count = int(finite_mask.sum().item())
        finite_frac = finite_count / float(numel)

        if finite_count == 0:
            return {
                "shape": shape,
                "numel": numel,
                "finite_frac": 0.0,
                "mean": None,
                "std": None,
                "l2_norm": None,
                "rms": None,
                "abs_max": None,
                "p01": None,
                "p50": None,
                "p99": None,
                "dead_frac": None,
                "neg_frac": None,
                "sat_frac": None,
                "kurtosis": None,
                "n_channels": None,
                "channel_std_median": None,
                "channel_std_min": None,
                "dead_channel_frac": None,
                "hist_edges": [],
                "hist_counts": [],
            }

        xf = x[finite_mask] if finite_count < numel else x.reshape(-1)
        mean_val = float(xf.mean().item())
        std_val = float(xf.std(unbiased=False).item())
        l2_val = float(torch.linalg.vector_norm(xf).item())
        rms_val = float(math.sqrt(float((xf * xf).mean().item())))
        abs_max = float(xf.abs().max().item())

        dead_frac = float((xf.abs() < 1e-6).to(torch.float32).mean().item())
        neg_frac = float((xf < 0.0).to(torch.float32).mean().item())
        sat_thresh = max(10.0, 5.0 * std_val)
        sat_frac = float((xf.abs() > sat_thresh).to(torch.float32).mean().item())

        if std_val > 1e-8:
            centered = (xf - mean_val) / std_val
            kurt_raw = float((centered.pow(4)).mean().item()) - 3.0
            kurtosis = max(-3.0, min(1000.0, kurt_raw))
        else:
            kurtosis = 0.0

        sample = _subsample_flat(xf.cpu())
        q_vals = torch.quantile(sample, torch.tensor([0.01, 0.50, 0.99], dtype=torch.float32))
        p01, p50, p99 = [float(v) for v in q_vals.tolist()]

        lo, hi = (p01, p99) if (p99 - p01) > 1e-6 else (float(sample.min().item()), float(sample.max().item()))
        if hi - lo <= 1e-6:
            lo -= 0.5
            hi += 0.5
        counts_np, edges_np = np.histogram(np.clip(sample.numpy(), lo, hi), bins=hist_bins, range=(lo, hi))

        ch_axis = _channel_axis(x)
        n_channels = None
        ch_std_median = None
        ch_std_min = None
        dead_channel_frac = None
        ch_means_np = None

        if ch_axis is not None and finite_count == numel:
            pos_axis = ch_axis if ch_axis >= 0 else x.ndim + ch_axis
            reduce_dims = tuple(d for d in range(x.ndim) if d != pos_axis)
            n_channels = int(x.shape[pos_axis])
            if reduce_dims:
                ch_std = x.std(dim=reduce_dims, unbiased=False)
                ch_std_median = float(ch_std.median().item())
                ch_std_min = float(ch_std.min().item())
                dead_channel_frac = float((ch_std < 1e-5).to(torch.float32).mean().item())
                if include_channel_means:
                    ch_means_np = x.mean(dim=reduce_dims).cpu().numpy()

        out: dict[str, Any] = {
            "shape": shape,
            "numel": numel,
            "finite_frac": round(finite_frac, 6),
            "mean": round(mean_val, 6),
            "std": round(std_val, 6),
            "l2_norm": round(l2_val, 4),
            "rms": round(rms_val, 6),
            "abs_max": round(abs_max, 6),
            "p01": round(p01, 6),
            "p50": round(p50, 6),
            "p99": round(p99, 6),
            "dead_frac": round(dead_frac, 6),
            "neg_frac": round(neg_frac, 6),
            "sat_frac": round(sat_frac, 6),
            "kurtosis": round(kurtosis, 4),
            "n_channels": n_channels,
            "channel_std_median": None if ch_std_median is None else round(ch_std_median, 6),
            "channel_std_min": None if ch_std_min is None else round(ch_std_min, 6),
            "dead_channel_frac": None if dead_channel_frac is None else round(dead_channel_frac, 6),
            "hist_edges": [round(float(e), 6) for e in edges_np.tolist()],
            "hist_counts": [int(c) for c in counts_np.tolist()],
        }
        if include_channel_means and ch_means_np is not None:
            out["_channel_means"] = ch_means_np
        return out


def compute_representation_geometry(
    features: torch.Tensor,
    labels: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Measure pre-logits effective rank, singular value decay, and class cosine separability."""
    with torch.no_grad():
        f = features.detach().to(torch.float32).cpu()
        if f.ndim == 4:
            f = f.mean(dim=(-2, -1))
        elif f.ndim == 3:
            f = f.mean(dim=1)
        elif f.ndim != 2:
            f = f.reshape(f.shape[0], -1)

        n, d = int(f.shape[0]), int(f.shape[1])
        if n < 2 or d < 1:
            return {"n_samples": n, "feature_dim": d, "effective_rank": 1.0, "effective_rank_ratio": 1.0}

        f_centered = f - f.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(f_centered)
        s_pos = s[s > 1e-12]
        if len(s_pos) > 0:
            p = s_pos / s_pos.sum()
            eff_rank = float(torch.exp(-torch.sum(p * torch.log(p))).item())
            s2 = s * s
            tot_e = float(s2.sum().clamp(min=1e-12).item())
            top1_e = float(s2[0].item() / tot_e)
            top5_e = float(s2[:5].sum().item() / tot_e)
            s_norm = (s[:20] / s[0].clamp(min=1e-12)).tolist()
        else:
            eff_rank = 1.0
            top1_e = 1.0
            top5_e = 1.0
            s_norm = [0.0]

        max_rank = max(1, min(n - 1, d))
        out: dict[str, Any] = {
            "n_samples": n,
            "feature_dim": d,
            "effective_rank": round(eff_rank, 4),
            "effective_rank_ratio": round(min(1.0, eff_rank / max_rank), 6),
            "top1_energy_frac": round(top1_e, 6),
            "top5_energy_frac": round(top5_e, 6),
            "singular_values_norm": [round(float(v), 6) for v in s_norm],
            "mean_intra_class_cos": None,
            "mean_inter_class_cos": None,
            "separability_margin": None,
        }

        if labels is not None and len(labels) == n:
            y = labels.detach().cpu().to(torch.long)
            norms = torch.linalg.vector_norm(f, dim=1, keepdim=True).clamp(min=1e-12)
            fn = f / norms
            cos = fn @ fn.T
            off_diag = ~torch.eye(n, dtype=torch.bool)
            same = (y[:, None] == y[None, :]) & off_diag
            diff = (y[:, None] != y[None, :]) & off_diag
            intra = float(cos[same].mean().item()) if same.any() else None
            inter = float(cos[diff].mean().item()) if diff.any() else None
            margin = (intra - inter) if (intra is not None and inter is not None) else None
            out["mean_intra_class_cos"] = None if intra is None else round(intra, 6)
            out["mean_inter_class_cos"] = None if inter is None else round(inter, 6)
            out["separability_margin"] = None if margin is None else round(margin, 6)

        return out


def _param_group_name(param_name: str) -> str:
    """Map raw PyTorch parameter name into a concise, depth-ordered layer group."""
    parts = param_name.split(".")
    if len(parts) <= 1:
        return param_name
    if parts[0] in ("stem", "patch_embed", "norm", "fc_norm", "avgpool", "fc", "conv1", "bn1"):
        return parts[0]
    if parts[0] == "head":
        return ".".join(parts[:2]) if parts[1] in ("pre_logits", "fc", "norm") else "head"
    if parts[0] in ("stages", "layers") and len(parts) >= 4 and parts[2] == "blocks":
        return f"{parts[0]}.{parts[1]}.blocks.{parts[3]}"
    if parts[0] == "blocks" and len(parts) >= 2:
        return f"blocks.{parts[1]}"
    if parts[0].startswith("layer") and len(parts) >= 2:
        return f"{parts[0]}.{parts[1]}"
    if parts[0] == "features" and len(parts) >= 2:
        return f"features.{parts[1]}"
    if parts[0] == "classifier":
        return "classifier"
    return ".".join(parts[:2])


def _largest_matrix_spectral_stats(params: list[torch.Tensor]) -> tuple[float | None, float | None]:
    """Compute spectral norm and stable rank for the largest matrix/conv tensor in a group."""
    mat_tensors = [p for p in params if p.ndim >= 2]
    if not mat_tensors:
        return None, None
    best = max(mat_tensors, key=lambda t: t.numel())
    with torch.no_grad():
        w = best.detach().to(torch.float32).cpu()
        w2 = w.reshape(w.shape[0], -1)
        m, n = int(w2.shape[0]), int(w2.shape[1])
        frob_sq = float((w2 * w2).sum().item())
        if min(m, n) <= 1024 and max(m, n) <= 4096:
            s0 = float(torch.linalg.svdvals(w2)[0].item())
        else:
            # Deterministic 8-step power iteration for very large weight matrices
            v = torch.ones(n, dtype=torch.float32) / math.sqrt(max(1, n))
            for _ in range(8):
                u = w2 @ v
                u_norm = float(torch.linalg.vector_norm(u).item())
                if u_norm < 1e-12:
                    break
                u = u / u_norm
                v = w2.T @ u
                v_norm = float(torch.linalg.vector_norm(v).item())
                if v_norm < 1e-12:
                    break
                v = v / v_norm
            s0 = float(torch.linalg.vector_norm(w2 @ v).item())
        stable_rank = frob_sq / max(s0 * s0, 1e-12)
        return round(s0, 6), round(stable_rank, 4)


def compute_parameter_and_grad_stats(
    model: nn.Module,
    include_spectral: bool = False,
    hist_bins: int = 16,
) -> dict[str, Any]:
    """Aggregate parameter norms, weight distributions, gradient flow, and optional spectral norms."""
    groups: OrderedDict[str, list[tuple[str, nn.Parameter]]] = OrderedDict()
    total_params = 0
    trainable_params = 0
    nan_inf_params = 0
    nan_inf_grads = 0
    zero_grad_elems = 0
    total_grad_elems = 0
    global_param_sq = 0.0
    global_grad_sq = 0.0

    for name, param in model.named_parameters():
        gname = _param_group_name(name)
        groups.setdefault(gname, []).append((name, param))
        n = int(param.numel())
        total_params += n
        if param.requires_grad:
            trainable_params += n
        with torch.no_grad():
            pf = param.detach().to(torch.float32)
            bad_p = int((~torch.isfinite(pf)).sum().item())
            nan_inf_params += bad_p
            if bad_p == 0:
                global_param_sq += float((pf * pf).sum().item())
            if param.grad is not None:
                gf = param.grad.detach().to(torch.float32)
                bad_g = int((~torch.isfinite(gf)).sum().item())
                nan_inf_grads += bad_g
                total_grad_elems += n
                zero_grad_elems += int((gf.abs() < 1e-10).sum().item())
                if bad_g == 0:
                    global_grad_sq += float((gf * gf).sum().item())

    layer_rows: list[dict[str, Any]] = []
    for depth_idx, (gname, items) in enumerate(groups.items()):
        p_tensors = [p.detach().to(torch.float32).reshape(-1) for _, p in items]
        g_tensors = [p.grad.detach().to(torch.float32).reshape(-1) for _, p in items if p.grad is not None]
        p_cat = torch.cat(p_tensors)
        n_grp = int(p_cat.numel())
        trainable_grp = any(p.requires_grad for _, p in items)

        p_finite = p_cat[torch.isfinite(p_cat)]
        if len(p_finite) > 0:
            p_l2 = float(torch.linalg.vector_norm(p_finite).item())
            p_rms = float(math.sqrt(float((p_finite * p_finite).mean().item())))
            p_mean = float(p_finite.mean().item())
            p_std = float(p_finite.std(unbiased=False).item())
            p_abs_max = float(p_finite.abs().max().item())
            near_zero = float((p_finite.abs() < 1e-4).to(torch.float32).mean().item())
        else:
            p_l2 = p_rms = p_mean = p_std = p_abs_max = 0.0
            near_zero = 0.0

        grad_l2 = None
        grad_rms = None
        grad_abs_max = None
        zero_grad_frac = None
        grad_to_weight = None
        if g_tensors:
            g_cat = torch.cat(g_tensors)
            g_finite = g_cat[torch.isfinite(g_cat)]
            if len(g_finite) > 0:
                grad_l2 = float(torch.linalg.vector_norm(g_finite).item())
                grad_rms = float(math.sqrt(float((g_finite * g_finite).mean().item())))
                grad_abs_max = float(g_finite.abs().max().item())
                zero_grad_frac = float((g_finite.abs() < 1e-10).to(torch.float32).mean().item())
                grad_to_weight = grad_l2 / max(p_l2, 1e-12)

        row: dict[str, Any] = {
            "name": gname,
            "depth_idx": depth_idx,
            "numel": n_grp,
            "trainable": trainable_grp,
            "param_l2": round(p_l2, 5),
            "param_rms": round(p_rms, 6),
            "param_mean": round(p_mean, 6),
            "param_std": round(p_std, 6),
            "param_abs_max": round(p_abs_max, 6),
            "near_zero_frac": round(near_zero, 6),
            "grad_l2": None if grad_l2 is None else round(grad_l2, 6),
            "grad_rms": None if grad_rms is None else round(grad_rms, 8),
            "grad_abs_max": None if grad_abs_max is None else round(grad_abs_max, 6),
            "zero_grad_frac": None if zero_grad_frac is None else round(zero_grad_frac, 6),
            "grad_to_weight_ratio": None if grad_to_weight is None else round(grad_to_weight, 6),
        }

        if include_spectral:
            spec_norm, stable_rank = _largest_matrix_spectral_stats([p for _, p in items])
            row["spectral_norm"] = spec_norm
            row["stable_rank"] = stable_rank

            sample_w = _subsample_flat(p_finite.cpu(), max_elems=60_000)
            if len(sample_w) > 0:
                q_w = torch.quantile(sample_w, torch.tensor([0.01, 0.99], dtype=torch.float32))
                w_lo, w_hi = float(q_w[0].item()), float(q_w[1].item())
                if w_hi - w_lo <= 1e-6:
                    w_lo, w_hi = float(sample_w.min().item()) - 0.1, float(sample_w.max().item()) + 0.1
                w_cnt, w_edges = np.histogram(np.clip(sample_w.numpy(), w_lo, w_hi), bins=hist_bins, range=(w_lo, w_hi))
                row["weight_hist_edges"] = [round(float(e), 6) for e in w_edges.tolist()]
                row["weight_hist_counts"] = [int(c) for c in w_cnt.tolist()]

        layer_rows.append(row)

    trainable_with_grads = [r for r in layer_rows if r["trainable"] and r["grad_rms"] is not None]
    early_to_late_ratio = None
    if len(trainable_with_grads) >= 4:
        k = max(1, len(trainable_with_grads) // 4)
        early_med = float(np.median([r["grad_rms"] for r in trainable_with_grads[:k]]))
        late_med = float(np.median([r["grad_rms"] for r in trainable_with_grads[-k:]]))
        if late_med > 1e-12:
            early_to_late_ratio = round(early_med / late_med, 6)

    return {
        "summary": {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "n_layer_groups": len(layer_rows),
            "global_param_l2": round(math.sqrt(global_param_sq), 4),
            "global_grad_l2": round(math.sqrt(global_grad_sq), 6),
            "nan_inf_param_count": nan_inf_params,
            "nan_inf_grad_count": nan_inf_grads,
            "zero_grad_param_frac": round(zero_grad_elems / max(1, total_grad_elems), 6) if total_grad_elems else 0.0,
            "early_to_late_grad_ratio": early_to_late_ratio,
        },
        "layers": layer_rows,
    }


def diagnose_internal_health(snapshot: dict[str, Any]) -> list[dict[str, str]]:
    """Evaluate an internal probe or training epoch snapshot and return educational diagnostic findings."""
    findings: list[dict[str, str]] = []
    param_summary = snapshot.get("param_summary") or {}
    layers = snapshot.get("layers") or []
    acts = snapshot.get("activations") or []
    rep = snapshot.get("representation") or {}
    drift = snapshot.get("overexposed_drift") or []
    step_grads = snapshot.get("step_grad_norm") or {}

    nan_p = int(param_summary.get("nan_inf_param_count") or 0)
    nan_g = int(param_summary.get("nan_inf_grad_count") or 0)
    if nan_p > 0 or nan_g > 0:
        findings.append(
            {
                "severity": "error",
                "category": "params",
                "title": "Non-finite parameters or gradients detected",
                "detail": f"Found {nan_p} non-finite weights and {nan_g} non-finite gradients.",
            }
        )

    bad_acts = [a["name"] for a in acts if (a.get("finite_frac") is not None and a["finite_frac"] < 1.0)]
    if bad_acts:
        findings.append(
            {
                "severity": "error",
                "category": "activations",
                "title": "Non-finite activations detected",
                "detail": f"NaN/Inf activations observed in {len(bad_acts)} layer(s): {', '.join(bad_acts[:4])}.",
            }
        )

    ratio = param_summary.get("early_to_late_grad_ratio")
    if ratio is not None:
        if ratio < 0.02:
            findings.append(
                {
                    "severity": "warn",
                    "category": "gradients",
                    "title": f"Vanishing early-layer gradient flow (ratio={ratio:.4f})",
                    "detail": "First-quarter backbone layers receive <2% of late-layer gradient RMS; check skip connections, normalization, or LLRD floor.",
                }
            )
        elif ratio > 50.0:
            findings.append(
                {
                    "severity": "warn",
                    "category": "gradients",
                    "title": f"Amplified early-layer gradients (ratio={ratio:.2f})",
                    "detail": "Early layers show >50x larger gradient RMS than late layers; monitor stability.",
                }
            )

    pre_max = step_grads.get("pre_clip_max")
    if pre_max is not None and pre_max > 20.0:
        findings.append(
            {
                "severity": "warn",
                "category": "gradients",
                "title": f"Gradient spike before clipping (max={pre_max:.2f})",
                "detail": f"Clipped {100.0 * float(step_grads.get('clip_rate') or 0.0):.1f}% of optimizer steps in this epoch.",
            }
        )

    dead_act_layers = [
        (a["name"], a["dead_frac"])
        for a in acts
        if a.get("dead_frac") is not None and a["dead_frac"] > 0.30
    ]
    if dead_act_layers:
        worst = max(dead_act_layers, key=lambda x: x[1])
        findings.append(
            {
                "severity": "warn",
                "category": "activations",
                "title": f"High dead-unit fraction ({100 * worst[1]:.1f}% at {worst[0]})",
                "detail": f"{len(dead_act_layers)} layer(s) have >30% near-zero activations (|a| < 1e-6), common under ReLU collapse or high LR.",
            }
        )

    dead_ch_layers = [
        (a["name"], a["dead_channel_frac"])
        for a in acts
        if a.get("dead_channel_frac") is not None and a["dead_channel_frac"] > 0.10
    ]
    if dead_ch_layers:
        worst = max(dead_ch_layers, key=lambda x: x[1])
        findings.append(
            {
                "severity": "warn",
                "category": "activations",
                "title": f"Dead channels detected ({100 * worst[1]:.1f}% at {worst[0]})",
                "detail": "Channels with near-zero spatial/batch variance carry no discriminative signal.",
            }
        )

    outlier_layers = [
        (a["name"], a["kurtosis"])
        for a in acts
        if a.get("kurtosis") is not None and a["kurtosis"] > 50.0
    ]
    if outlier_layers:
        worst = max(outlier_layers, key=lambda x: x[1])
        findings.append(
            {
                "severity": "info",
                "category": "activations",
                "title": f"Heavy-tailed activation outliers (kurtosis={worst[1]:.1f} at {worst[0]})",
                "detail": "High kurtosis (>50) often marks ViT register/CLS outlier norms or extreme feature spikes.",
            }
        )

    upd_logs = [
        (lyr["name"], lyr["log10_update_ratio"])
        for lyr in layers
        if lyr.get("log10_update_ratio") is not None
    ]
    if upd_logs:
        late_upd = upd_logs[-max(1, len(upd_logs) // 3) :]
        out_range = [(nm, val) for nm, val in late_upd if val < -4.5 or val > -1.5]
        if out_range:
            nm, val = out_range[-1]
            kind = "too tiny (under-updating)" if val < -4.5 else "too aggressive"
            findings.append(
                {
                    "severity": "info",
                    "category": "updates",
                    "title": f"Late-layer update ratio {kind} (log10={val:.2f} at {nm})",
                    "detail": "Karpathy's empirical target for stable fine-tuning is ~1e-3 (log10 ~ -3.0); early LLRD layers intentionally run lower.",
                }
            )

    eff_ratio = rep.get("effective_rank_ratio")
    if eff_ratio is not None and eff_ratio < 0.15:
        findings.append(
            {
                "severity": "warn",
                "category": "representation",
                "title": f"Low pre-logits effective rank ratio ({eff_ratio:.3f})",
                "detail": "Representation variance is concentrated in very few singular directions (possible feature collapse).",
            }
        )

    sep_margin = rep.get("separability_margin")
    if sep_margin is not None and sep_margin < 0.0:
        findings.append(
            {
                "severity": "warn",
                "category": "representation",
                "title": f"Negative intra-vs-inter class cosine margin ({sep_margin:.3f})",
                "detail": "Unpretrained or collapsed features do not cluster same-class galaxies closer than different classes.",
            }
        )

    if drift:
        peak = max(drift, key=lambda d: float(d.get("mean_shift") or 0.0))
        if float(peak.get("mean_shift") or 0.0) > 0.75:
            findings.append(
                {
                    "severity": "warn",
                    "category": "drift",
                    "title": f"Large Clean->Overexposed activation drift ({peak['mean_shift']:.2f} sigma at {peak['name']})",
                    "detail": "Overexposed frames shift normalized activations strongly at this depth, explaining raw-overexposed accuracy drops.",
                }
            )

    if not any(f["severity"] in ("warn", "error") for f in findings):
        findings.append(
            {
                "severity": "ok",
                "category": "params",
                "title": "Healthy internal signal propagation",
                "detail": "Finite activations/gradients, balanced depth-wise gradient flow, and well-conditioned feature norms.",
            }
        )
    return findings


class InternalDiagnosticsMonitor:
    """Attach lightweight forward hooks and CPU-side update trackers during PyTorch training."""

    def __init__(
        self,
        model: nn.Module,
        out_path: Path | None = None,
        max_probe_modules: int = 20,
        track_update_ratio: bool = True,
    ) -> None:
        self.model = model
        self.out_path = Path(out_path) if out_path is not None else None
        self.max_probe_modules = int(max_probe_modules)
        self.track_update_ratio = bool(track_update_ratio)

        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._probe_modules: list[tuple[str, nn.Module]] = []
        self._capture_acts = False
        self._latest_acts: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._latest_prelogits: torch.Tensor | None = None
        self._prev_weights: dict[str, torch.Tensor] = {}

        self._grad_norms_pre: list[float] = []
        self._grad_norms_post: list[float] = []
        self._clip_hits = 0
        self._step_count = 0
        self._layer_grad_snapshot: dict[str, dict[str, Any]] = {}
        self.attach()

    def __enter__(self) -> InternalDiagnosticsMonitor:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.detach()

    def attach(self) -> None:
        """Register forward hooks on representative model modules if not already attached."""
        if self._handles:
            return
        self._probe_modules = select_probe_modules(self.model, max_modules=self.max_probe_modules)
        for idx, (name, mod) in enumerate(self._probe_modules):
            def _make_hook(layer_name: str, depth_i: int):
                def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
                    if not self._capture_acts:
                        return
                    tensor = _unwrap_tensor(output)
                    if tensor is None or tensor.numel() == 0:
                        return
                    stats = compute_activation_stats(tensor, hist_bins=16, include_channel_means=False)
                    stats["name"] = layer_name
                    stats["depth_idx"] = depth_i
                    self._latest_acts[layer_name] = stats
                return _hook

            self._handles.append(mod.register_forward_hook(_make_hook(name, idx)))

        pre_target = find_classifier_linear(self.model)
        if pre_target is not None:
            _cls_name, cls_mod = pre_target

            def _prelogits_hook(_module: nn.Module, inputs: tuple[Any, ...], _output: Any) -> None:
                if not self._capture_acts or not inputs:
                    return
                inp = _unwrap_tensor(inputs[0])
                if inp is not None and inp.numel() > 0:
                    self._latest_prelogits = inp.detach().to(torch.float32).cpu()

            self._handles.append(cls_mod.register_forward_hook(_prelogits_hook))

    def detach(self) -> None:
        """Remove all registered hooks and release cached CPU weight snapshots."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._prev_weights.clear()
        self._latest_acts.clear()
        self._latest_prelogits = None

    def arm_activation_capture(self) -> None:
        """Enable activation capture for the next forward pass."""
        self._latest_acts.clear()
        self._latest_prelogits = None
        self._capture_acts = True

    def disarm_activation_capture(self) -> None:
        """Disable activation capture so subsequent batches incur zero hook overhead."""
        self._capture_acts = False

    def begin_epoch(self, epoch: int, stage: int = 1) -> None:
        """Reset per-epoch accumulators, arm first-batch activation capture, and snapshot weights on CPU."""
        self._grad_norms_pre.clear()
        self._grad_norms_post.clear()
        self._clip_hits = 0
        self._step_count = 0
        self._layer_grad_snapshot.clear()
        self.arm_activation_capture()

        self._prev_weights.clear()
        if self.track_update_ratio:
            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    if param.requires_grad:
                        self._prev_weights[name] = param.detach().to(device="cpu", dtype=torch.float32).clone()

    def record_backward_step(
        self,
        grad_norm_pre_clip: float,
        grad_norm_post_clip: float | None = None,
        clip_max_norm: float | None = None,
        capture_layer_grads: bool = False,
    ) -> None:
        """Record optimizer step gradient norm statistics and optional per-layer gradient profile."""
        self.disarm_activation_capture()
        g_pre = float(grad_norm_pre_clip)
        if math.isfinite(g_pre):
            self._grad_norms_pre.append(g_pre)
        if grad_norm_post_clip is not None and math.isfinite(float(grad_norm_post_clip)):
            self._grad_norms_post.append(float(grad_norm_post_clip))
        if clip_max_norm is not None and g_pre > float(clip_max_norm):
            self._clip_hits += 1
        self._step_count += 1

        if capture_layer_grads and not self._layer_grad_snapshot:
            grad_stats = compute_parameter_and_grad_stats(self.model, include_spectral=False)
            for row in grad_stats["layers"]:
                self._layer_grad_snapshot[row["name"]] = row

    def end_epoch(
        self,
        epoch: int,
        stage: int = 1,
        optimizer: torch.optim.Optimizer | None = None,
        train_loss: float | None = None,
        val_summary: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Finalize epoch telemetry, compute ``||dW||/||W||`` update ratios, and append JSONL."""
        self.disarm_activation_capture()
        param_stats = compute_parameter_and_grad_stats(self.model, include_spectral=False)

        # Compute exact CPU weight delta norm ||dW|| / ||W|| per layer group
        delta_sq_by_group: dict[str, float] = {}
        weight_sq_by_group: dict[str, float] = {}
        if self.track_update_ratio and self._prev_weights:
            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    prev = self._prev_weights.get(name)
                    if prev is None:
                        continue
                    cur = param.detach().to(device="cpu", dtype=torch.float32)
                    diff = cur - prev
                    gname = _param_group_name(name)
                    delta_sq_by_group[gname] = delta_sq_by_group.get(gname, 0.0) + float((diff * diff).sum().item())
                    weight_sq_by_group[gname] = weight_sq_by_group.get(gname, 0.0) + float((prev * prev).sum().item())
        self._prev_weights.clear()

        merged_layers: list[dict[str, Any]] = []
        for row in param_stats["layers"]:
            gname = row["name"]
            snap = self._layer_grad_snapshot.get(gname, {})
            if row["grad_l2"] is None and snap:
                for key in ("grad_l2", "grad_rms", "grad_abs_max", "zero_grad_frac", "grad_to_weight_ratio"):
                    row[key] = snap.get(key)

            d_sq = delta_sq_by_group.get(gname)
            w_sq = weight_sq_by_group.get(gname)
            if d_sq is not None and w_sq is not None and w_sq > 1e-18:
                upd_ratio = math.sqrt(d_sq) / math.sqrt(w_sq)
                row["update_ratio"] = round(upd_ratio, 8)
                row["log10_update_ratio"] = round(math.log10(max(upd_ratio, 1e-12)), 4)
            else:
                row["update_ratio"] = None
                row["log10_update_ratio"] = None
            merged_layers.append(row)

        # Recompute early/late grad ratio if snapshot populated layer grads
        trainable_grads = [r for r in merged_layers if r["trainable"] and r["grad_rms"] is not None]
        if len(trainable_grads) >= 4 and param_stats["summary"]["early_to_late_grad_ratio"] is None:
            k = max(1, len(trainable_grads) // 4)
            e_med = float(np.median([r["grad_rms"] for r in trainable_grads[:k]]))
            l_med = float(np.median([r["grad_rms"] for r in trainable_grads[-k:]]))
            if l_med > 1e-12:
                param_stats["summary"]["early_to_late_grad_ratio"] = round(e_med / l_med, 6)

        rep_geom = (
            compute_representation_geometry(self._latest_prelogits)
            if self._latest_prelogits is not None and self._latest_prelogits.shape[0] >= 2
            else {}
        )
        self._latest_prelogits = None

        pre_arr = np.asarray(self._grad_norms_pre, dtype=np.float64)
        step_grad_summary = {
            "n_steps": int(self._step_count),
            "pre_clip_mean": round(float(pre_arr.mean()), 6) if len(pre_arr) else None,
            "pre_clip_max": round(float(pre_arr.max()), 6) if len(pre_arr) else None,
            "pre_clip_p95": round(float(np.percentile(pre_arr, 95)), 6) if len(pre_arr) else None,
            "clip_rate": round(self._clip_hits / max(1, self._step_count), 6) if self._step_count else 0.0,
        }

        lr_groups = []
        if optimizer is not None:
            lr_groups = sorted({round(float(pg["lr"]), 10) for pg in optimizer.param_groups})

        record: dict[str, Any] = {
            "epoch": int(epoch),
            "stage": int(stage),
            "train_loss": None if train_loss is None else round(float(train_loss), 6),
            "val_summary": val_summary or {},
            "lr_min": lr_groups[0] if lr_groups else None,
            "lr_max": lr_groups[-1] if lr_groups else None,
            "step_grad_norm": step_grad_summary,
            "param_summary": param_stats["summary"],
            "layers": merged_layers,
            "activations": list(self._latest_acts.values()),
            "representation": rep_geom,
            "extra": extra or {},
        }
        record["health_findings"] = diagnose_internal_health(record)

        if self.out_path is not None:
            append_jsonl(record, self.out_path)
        return record
