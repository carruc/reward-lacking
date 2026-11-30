"""Unified artifact discovery, ensemble reconstruction, prediction loaders, and Public LB ledger."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data.cleaning import DEFAULT_CLEAN_FOLDS
from diagnostics import (
    ARTIFACTS_ROOT,
    CATALOG_PATH,
    CLASS_NAMES,
    CLASS_SHORT_NAMES,
    LEDGER_PATH,
    NUM_CLASSES,
    PROBES_DIR,
    REPO_ROOT,
    write_json_atomic,
)
from diagnostics.external import compute_distribution_stats, normalize_probs, parse_history_csv, softmax_np
from model.overnight.splits import DEFAULT_OVEREXPOSED_FOLDS
from model.predict import DEFAULT_TEST_CSV

ABLATIONS_ROOT = ARTIFACTS_ROOT / "ablations"
CKPTS_ROOT = ARTIFACTS_ROOT / "checkpoints"
SUBMISSIONS_ROOT = ARTIFACTS_ROOT / "submissions"

DEFAULT_LEADERBOARD_SEED: list[dict[str, Any]] = [
    {
        "id": "sub_1",
        "date": "2026-11-26",
        "name": "Sub #1 — EfficientNetV2-S (stage3e, Fold 0, 4x TTA)",
        "commit": "07e562c",
        "local_cv_wf1": 0.8519,
        "local_cv_scope": "Fold 0 (601)",
        "public_lb": 0.8328,
        "submission_csv": "artifacts/submissions/sub_best_single_efficientnet_v2_s_stage3e_fold0_tta4.csv",
        "probs_path": "artifacts/submissions/probs_efficientnet_v2_s__pretrained__stage3e_skylevel_photo__fold0_tta4.npy",
        "linked_run_id": "fold0_stage3/efficientnet_v2_s__pretrained__stage3e_skylevel_photo__fold0",
        "notes": "First submission: 16px outer-sky median leveling to 33/255 + 4x TTA.",
    },
    {
        "id": "sub_2a",
        "date": "2026-11-28",
        "name": "Sub #2A — Clean 4-Backbone opt_logit Ensemble (8x TTA)",
        "commit": "9e8d3c5",
        "local_cv_wf1": 0.8649,
        "local_cv_scope": "5-Fold OOF (3,004)",
        "public_lb": 0.8555,
        "submission_csv": "artifacts/submissions/sub_281126_clean_ensemble.csv",
        "probs_path": "artifacts/submissions/probs_sub_281126_clean_ensemble.npy",
        "linked_run_id": "ensemble/overnight_281126__clean_opt_logit",
        "notes": "Nested-CV logit blend (ConvNeXt-L 0.518, DINOv2-L 0.279, EVA-02-L 0.157, Swin-L 0.046).",
    },
    {
        "id": "sub_2b",
        "date": "2026-11-28",
        "name": "Sub #2B — Hedged Ensemble (0.50 Clean + 0.50 Hedged ConvNeXt-L, 8x TTA)",
        "commit": "9e8d3c5",
        "local_cv_wf1": 0.8659,
        "local_cv_scope": "5-Fold OOF (3,004)",
        "public_lb": 0.8584,
        "submission_csv": "artifacts/submissions/sub_281126_hedged_ensemble.csv",
        "probs_path": "artifacts/submissions/probs_sub_281126_hedged_ensemble.npy",
        "linked_run_id": "ensemble/overnight_281126__hedged_050",
        "notes": "50/50 blend of Clean Ensemble + contrast-restored overexposed hedged ConvNeXt-Large.",
    },
]


def _rel(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _abs(rel_or_abs: str | Path | None) -> Path | None:
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_leaderboard(path: Path = LEDGER_PATH) -> list[dict[str, Any]]:
    """Load the Public Leaderboard submission ledger, seeding defaults if missing."""
    path = Path(path)
    if not path.exists():
        write_json_atomic(DEFAULT_LEADERBOARD_SEED, path)
        return [dict(item) for item in DEFAULT_LEADERBOARD_SEED]
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "entries" in data:
        return list(data["entries"])
    return list(data) if isinstance(data, list) else []


def upsert_leaderboard_entry(entry: dict[str, Any], path: Path = LEDGER_PATH) -> list[dict[str, Any]]:
    """Validate and insert or update an entry in the Public Leaderboard ledger."""
    name = str(entry.get("name", "")).strip()
    if not name:
        raise ValueError("Leaderboard entry requires a non-empty 'name'.")
    try:
        public_lb = float(entry["public_lb"])
    except (KeyError, TypeError, ValueError) as err:
        raise ValueError("Leaderboard entry requires a numeric 'public_lb' in [0, 1].") from err
    if not (0.0 <= public_lb <= 1.0):
        raise ValueError(f"'public_lb' must be in [0, 1], got {public_lb}.")

    local_cv = entry.get("local_cv_wf1")
    local_cv_f = None
    if local_cv is not None and str(local_cv).strip() != "":
        local_cv_f = float(local_cv)
        if not (0.0 <= local_cv_f <= 1.0):
            raise ValueError(f"'local_cv_wf1' must be in [0, 1], got {local_cv_f}.")

    entries = load_leaderboard(path)
    entry_id = str(entry.get("id") or "").strip()
    if not entry_id:
        existing_ids = {str(e.get("id")) for e in entries}
        idx = len(entries) + 1
        while f"sub_{idx}" in existing_ids:
            idx += 1
        entry_id = f"sub_{idx}"

    cleaned = {
        "id": entry_id,
        "date": str(entry.get("date") or datetime.now(timezone.utc).strftime("%Y-%m-%d")),
        "name": name,
        "commit": str(entry.get("commit") or "").strip(),
        "local_cv_wf1": None if local_cv_f is None else round(local_cv_f, 6),
        "local_cv_scope": str(entry.get("local_cv_scope") or "").strip(),
        "public_lb": round(public_lb, 6),
        "submission_csv": str(entry.get("submission_csv") or "").strip(),
        "probs_path": str(entry.get("probs_path") or "").strip(),
        "linked_run_id": str(entry.get("linked_run_id") or "").strip(),
        "notes": str(entry.get("notes") or "").strip(),
    }

    replaced = False
    for i, existing in enumerate(entries):
        if existing.get("id") == entry_id:
            entries[i] = cleaned
            replaced = True
            break
    if not replaced:
        entries.append(cleaned)

    write_json_atomic(entries, path)
    return entries


def load_clean_and_ov_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load canonical Clean (3,004) and Overexposed (996) validation split DataFrames."""
    clean_df = pd.read_csv(DEFAULT_CLEAN_FOLDS)
    clean_df["id"] = clean_df["id"].astype(str)
    clean_df["label"] = clean_df["label"].astype(int)
    clean_df["fold"] = clean_df["fold"].astype(int)

    ov_df = pd.read_csv(DEFAULT_OVEREXPOSED_FOLDS)
    ov_df["id"] = ov_df["id"].astype(str)
    ov_df["true_label"] = ov_df["true_label"].astype(int)
    ov_df["matched_fold"] = ov_df["matched_fold"].astype(int)
    return clean_df, ov_df


def _discover_ablation_suites() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not ABLATIONS_ROOT.exists():
        return runs

    for suite_dir in sorted(p for p in ABLATIONS_ROOT.iterdir() if p.is_dir()):
        suite = suite_dir.name
        for run_dir in sorted(p for p in suite_dir.iterdir() if p.is_dir()):
            metrics_path = run_dir / "metrics.json"
            hist_path = run_dir / "history.csv"
            if not metrics_path.exists() and not hist_path.exists():
                continue

            m = _read_json(metrics_path) if metrics_path.exists() else {}
            run_name = run_dir.name
            run_id = f"{suite}/{run_name}"
            ckpt_path = CKPTS_ROOT / suite / f"{run_name}.pt"

            probs_path = run_dir / "val_probs.npy"
            hard_probs_path = run_dir / "hard_shifted_val_probs.npy"
            diag_jsonl = run_dir / "diagnostics.jsonl"

            test_probs_path = None
            if suite in ("fold0_stage3", "stage3_5fold"):
                candidate = SUBMISSIONS_ROOT / f"probs_{run_name}_tta4.npy"
                if candidate.exists():
                    test_probs_path = candidate

            runs.append(
                {
                    "id": run_id,
                    "label": run_name,
                    "kind": "single_fold",
                    "suite": suite,
                    "arch": str(m.get("arch", run_name.split("__")[0])),
                    "init": str(m.get("init", "pretrained" if "pretrained" in run_name else "scratch")),
                    "stage": str(m.get("stage", "")),
                    "fold": int(m.get("fold", 0)),
                    "status": "complete" if metrics_path.exists() else "in_progress",
                    "clean_wf1": m.get("best_val_weighted_f1"),
                    "clean_mf1": m.get("best_val_macro_f1"),
                    "clean_acc": m.get("best_val_acc"),
                    "shifted_wf1": m.get("shifted_val_weighted_f1"),
                    "hard_shifted_wf1": m.get("hard_shifted_val_weighted_f1"),
                    "ov_raw_wf1": None,
                    "ov_restored_wf1": None,
                    "best_epoch": m.get("best_epoch"),
                    "epochs_ran": m.get("epochs_ran"),
                    "train_time_sec": m.get("train_time_sec"),
                    "peak_vram_mb": m.get("peak_vram_mb"),
                    "has_history": hist_path.exists(),
                    "has_live_diagnostics": diag_jsonl.exists(),
                    "has_clean_eval": probs_path.exists(),
                    "has_ov_eval": False,
                    "has_test_preds": test_probs_path is not None,
                    "has_condrestore_test": False,
                    "has_checkpoint": ckpt_path.exists(),
                    "paths": {
                        "metrics": _rel(metrics_path),
                        "history": _rel(hist_path),
                        "diagnostics_jsonl": _rel(diag_jsonl),
                        "clean_probs": _rel(probs_path),
                        "clean_logits": None,
                        "hard_shifted_probs": _rel(hard_probs_path),
                        "ov_probs": None,
                        "ov_logits": None,
                        "ov_restored_probs": None,
                        "test_probs": _rel(test_probs_path),
                        "test_logits": None,
                        "test_probs_condrestore": None,
                        "checkpoint": _rel(ckpt_path),
                    },
                }
            )

        # Stage3 5-fold stitched OOFs & ensemble
        oof_summary_path = suite_dir / "oof_summary.json"
        if oof_summary_path.exists():
            oof_data = _read_json(oof_summary_path)
            family_oof_paths: dict[str, Path] = {}
            for fam in oof_data.get("completed_families", []):
                fam_name = str(fam["family"])
                oof_npy = suite_dir / f"oof_{fam_name}.npy"
                test_npy = SUBMISSIONS_ROOT / f"probs_{fam_name}_5fold_tta4.npy"
                if oof_npy.exists():
                    family_oof_paths[fam_name] = oof_npy
                runs.append(
                    {
                        "id": f"{suite}/oof__{fam_name}",
                        "label": f"{fam_name} (5-fold OOF)",
                        "kind": "stage3_oof",
                        "suite": suite,
                        "arch": str(fam.get("arch", "")),
                        "init": str(fam.get("init", "pretrained")),
                        "stage": str(fam.get("stage", "")),
                        "fold": None,
                        "status": "complete",
                        "clean_wf1": fam.get("weighted_f1"),
                        "clean_mf1": fam.get("macro_f1"),
                        "clean_acc": fam.get("accuracy"),
                        "shifted_wf1": None,
                        "hard_shifted_wf1": None,
                        "ov_raw_wf1": None,
                        "ov_restored_wf1": None,
                        "best_epoch": None,
                        "epochs_ran": None,
                        "train_time_sec": None,
                        "peak_vram_mb": None,
                        "has_history": False,
                        "has_live_diagnostics": False,
                        "has_clean_eval": oof_npy.exists(),
                        "has_ov_eval": False,
                        "has_test_preds": test_npy.exists(),
                        "has_condrestore_test": False,
                        "has_checkpoint": False,
                        "paths": {
                            "clean_probs": _rel(oof_npy),
                            "test_probs": _rel(test_npy),
                        },
                    }
                )

            w_ens = oof_data.get("oof_ensemble_weighted")
            if isinstance(w_ens, dict) and w_ens.get("weights"):
                ens_weights = {str(k): float(v) for k, v in w_ens["weights"].items()}
                sources = {k: _rel(family_oof_paths[k]) for k in ens_weights if k in family_oof_paths}
                test_sources = {
                    k: _rel(SUBMISSIONS_ROOT / f"probs_{k}_5fold_tta4.npy")
                    for k in ens_weights
                    if (SUBMISSIONS_ROOT / f"probs_{k}_5fold_tta4.npy").exists()
                }
                if len(sources) == len(ens_weights):
                    runs.append(
                        {
                            "id": f"ensemble/{suite}__weighted_060_040",
                            "label": "Stage 3a 5-Fold CNN Ensemble (0.6 ConvNeXt-Tiny + 0.4 EffNetV2-S)",
                            "kind": "ensemble",
                            "suite": suite,
                            "arch": "ensemble_cnn",
                            "init": "pretrained",
                            "stage": "stage3a_photo",
                            "fold": None,
                            "status": "complete",
                            "clean_wf1": w_ens.get("weighted_f1"),
                            "clean_mf1": w_ens.get("macro_f1"),
                            "clean_acc": w_ens.get("accuracy"),
                            "shifted_wf1": None,
                            "hard_shifted_wf1": None,
                            "ov_raw_wf1": None,
                            "ov_restored_wf1": None,
                            "best_epoch": None,
                            "epochs_ran": None,
                            "train_time_sec": None,
                            "peak_vram_mb": None,
                            "has_history": False,
                            "has_live_diagnostics": False,
                            "has_clean_eval": True,
                            "has_ov_eval": False,
                            "has_test_preds": len(test_sources) == len(ens_weights),
                            "has_condrestore_test": False,
                            "has_checkpoint": False,
                            "paths": {},
                            "recipe": {
                                "type": "weighted_blend",
                                "mode": "prob",
                                "weights": ens_weights,
                                "clean_probs_sources": sources,
                                "test_probs_sources": test_sources,
                            },
                        }
                    )
    return runs


def _discover_overnight_suites() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not ARTIFACTS_ROOT.exists():
        return runs

    for suite_dir in sorted(p for p in ARTIFACTS_ROOT.iterdir() if p.is_dir() and p.name.startswith("overnight_")):
        suite = suite_dir.name
        exp_map: dict[str, dict[str, Any]] = {}

        for exp_dir in sorted(p for p in suite_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
            exp_name = exp_dir.name
            parts = exp_name.split("__")
            fallback_arch = parts[0] if parts else exp_name
            fallback_loss = parts[1] if len(parts) >= 2 else "ce"

            # Per-fold runs
            for fold_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir() and p.name.startswith("fold")):
                fold_str = fold_dir.name.removeprefix("fold")
                if not fold_str.isdigit():
                    continue
                k = int(fold_str)
                metrics_path = fold_dir / "metrics.json"
                hist_path = fold_dir / "history.csv"
                if not metrics_path.exists() and not hist_path.exists():
                    continue

                m = _read_json(metrics_path) if metrics_path.exists() else {}
                diag_jsonl = fold_dir / "diagnostics.jsonl"
                clean_p = fold_dir / "val_clean_probs_tta8.npy"
                clean_l = fold_dir / "val_clean_logits_tta8.npy"
                ov_p = fold_dir / "val_overexposed_probs_tta8.npy"
                ov_l = fold_dir / "val_overexposed_logits_tta8.npy"
                ov_rest_p = fold_dir / "val_overexposed_restored_probs_tta8.npy"

                test_p = exp_dir / f"fold{k}_test_probs.npy"
                test_l = exp_dir / f"fold{k}_test_logits.npy"
                test_p_cr = exp_dir / f"fold{k}_test_probs_condrestore.npy"
                ckpt_path = CKPTS_ROOT / suite / exp_name / f"{exp_name}__fold{k}.pt"

                is_complete = metrics_path.exists()
                clean_wf1 = m.get("clean_val_wf1_tta8")
                clean_acc = m.get("clean_val_acc_tta8")
                if clean_wf1 is None and hist_path.exists():
                    parsed_h = parse_history_csv(hist_path)
                    clean_wf1 = parsed_h["summary"].get("best_wf1")

                runs.append(
                    {
                        "id": f"{suite}/{exp_name}/fold{k}",
                        "label": f"{exp_name} (fold {k})",
                        "kind": "overnight_fold",
                        "suite": suite,
                        "arch": str(m.get("backbone_key", fallback_arch)),
                        "init": "pretrained",
                        "stage": "hedged_gamma" if m.get("include_overexposed") or "hedged" in exp_name else fallback_loss,
                        "fold": k,
                        "status": "complete" if is_complete else "in_progress",
                        "clean_wf1": clean_wf1,
                        "clean_mf1": m.get("clean_val_mf1_tta8"),
                        "clean_acc": clean_acc,
                        "shifted_wf1": None,
                        "hard_shifted_wf1": None,
                        "ov_raw_wf1": m.get("overexposed_val_wf1_tta8"),
                        "ov_restored_wf1": m.get("overexposed_restored_val_wf1_tta8"),
                        "best_epoch": m.get("best_epoch"),
                        "epochs_ran": m.get("epochs_ran"),
                        "train_time_sec": m.get("train_time_sec"),
                        "peak_vram_mb": m.get("peak_vram_mb"),
                        "has_history": hist_path.exists(),
                        "has_live_diagnostics": diag_jsonl.exists(),
                        "has_clean_eval": clean_p.exists(),
                        "has_ov_eval": ov_p.exists(),
                        "has_test_preds": test_p.exists(),
                        "has_condrestore_test": test_p_cr.exists(),
                        "has_checkpoint": ckpt_path.exists(),
                        "paths": {
                            "metrics": _rel(metrics_path),
                            "history": _rel(hist_path),
                            "diagnostics_jsonl": _rel(diag_jsonl),
                            "clean_probs": _rel(clean_p),
                            "clean_logits": _rel(clean_l),
                            "ov_probs": _rel(ov_p),
                            "ov_logits": _rel(ov_l),
                            "ov_restored_probs": _rel(ov_rest_p),
                            "test_probs": _rel(test_p),
                            "test_logits": _rel(test_l),
                            "test_probs_condrestore": _rel(test_p_cr),
                            "checkpoint": _rel(ckpt_path),
                        },
                    }
                )

            # Stitched 5-fold OOF
            oof_m_path = exp_dir / "oof_metrics.json"
            if oof_m_path.exists():
                om = _read_json(oof_m_path)
                oof_cp = exp_dir / "oof_clean_probs.npy"
                oof_cl = exp_dir / "oof_clean_logits.npy"
                oof_op = exp_dir / "oof_overexposed_probs.npy"
                oof_orp = exp_dir / "oof_overexposed_restored_probs.npy"
                test_p = exp_dir / "test_probs.npy"
                test_l = exp_dir / "test_logits.npy"
                test_p_cr = exp_dir / "test_probs_condrestore.npy"

                entry = {
                    "id": f"{suite}/{exp_name}",
                    "label": f"{exp_name} (5-fold OOF)",
                    "kind": "overnight_oof",
                    "suite": suite,
                    "arch": str(om.get("backbone_key", fallback_arch)),
                    "init": "pretrained",
                    "stage": "hedged_gamma" if om.get("include_overexposed") else str(om.get("loss_type", fallback_loss)),
                    "fold": None,
                    "status": "complete",
                    "clean_wf1": om.get("clean_oof_weighted_f1"),
                    "clean_mf1": om.get("clean_oof_macro_f1"),
                    "clean_acc": om.get("clean_oof_accuracy"),
                    "shifted_wf1": None,
                    "hard_shifted_wf1": None,
                    "ov_raw_wf1": om.get("overexposed_oof_weighted_f1"),
                    "ov_restored_wf1": om.get("overexposed_restored_oof_weighted_f1"),
                    "best_epoch": None,
                    "epochs_ran": None,
                    "train_time_sec": om.get("total_train_time_sec"),
                    "peak_vram_mb": None,
                    "has_history": False,
                    "has_live_diagnostics": False,
                    "has_clean_eval": oof_cp.exists(),
                    "has_ov_eval": oof_op.exists(),
                    "has_test_preds": test_p.exists(),
                    "has_condrestore_test": test_p_cr.exists(),
                    "has_checkpoint": False,
                    "paths": {
                        "metrics": _rel(oof_m_path),
                        "clean_probs": _rel(oof_cp),
                        "clean_logits": _rel(oof_cl),
                        "ov_probs": _rel(oof_op),
                        "ov_restored_probs": _rel(oof_orp),
                        "test_probs": _rel(test_p),
                        "test_logits": _rel(test_l),
                        "test_probs_condrestore": _rel(test_p_cr),
                    },
                }
                runs.append(entry)
                exp_map[exp_name] = entry

        # Reconstruct overnight ensembles from ensemble_report.json
        ens_path = suite_dir / "ensemble_report.json"
        if ens_path.exists():
            rep = _read_json(ens_path)
            blend = rep.get("blend") or {}
            weights = {str(k): float(v) for k, v in (blend.get("weights") or {}).items()}
            mode = str(blend.get("mode", "logit"))
            clean_oof = rep.get("clean_ensemble_oof") or {}
            clean_mult_info = rep.get("clean_multipliers") or {}
            clean_mult = clean_mult_info.get("applied_multipliers") if clean_mult_info.get("applied") else None

            sub1_csv = Path(str(rep.get("submission_1_csv", "")))
            sub1_probs = SUBMISSIONS_ROOT / f"probs_{sub1_csv.stem}.npy" if sub1_csv.name else None

            if weights and all(k in exp_map for k in weights):
                clean_ens_id = f"ensemble/{suite}__clean_opt_{mode}"
                clean_ens_recipe = {
                    "type": "weighted_blend",
                    "mode": mode,
                    "weights": weights,
                    "multipliers": clean_mult,
                    "clean_probs_sources": {k: exp_map[k]["paths"]["clean_probs"] for k in weights},
                    "clean_logits_sources": {k: exp_map[k]["paths"].get("clean_logits") for k in weights},
                    "ov_probs_sources": {k: exp_map[k]["paths"].get("ov_probs") for k in weights},
                    "test_probs_sources": {k: exp_map[k]["paths"].get("test_probs") for k in weights},
                    "test_logits_sources": {k: exp_map[k]["paths"].get("test_logits") for k in weights},
                }
                runs.append(
                    {
                        "id": clean_ens_id,
                        "label": f"{suite} Clean 4-Backbone Ensemble ({mode})",
                        "kind": "ensemble",
                        "suite": suite,
                        "arch": "ensemble_multi",
                        "init": "pretrained",
                        "stage": f"opt_{mode}",
                        "fold": None,
                        "status": "complete",
                        "clean_wf1": clean_oof.get("weighted_f1"),
                        "clean_mf1": clean_oof.get("macro_f1"),
                        "clean_acc": clean_oof.get("accuracy"),
                        "shifted_wf1": None,
                        "hard_shifted_wf1": None,
                        "ov_raw_wf1": None,
                        "ov_restored_wf1": None,
                        "best_epoch": None,
                        "epochs_ran": None,
                        "train_time_sec": None,
                        "peak_vram_mb": None,
                        "has_history": False,
                        "has_live_diagnostics": False,
                        "has_clean_eval": True,
                        "has_ov_eval": all(exp_map[k]["has_ov_eval"] for k in weights),
                        "has_test_preds": bool(sub1_probs and sub1_probs.exists()),
                        "has_condrestore_test": False,
                        "has_checkpoint": False,
                        "paths": {
                            "metrics": _rel(ens_path),
                            "test_probs": _rel(sub1_probs),
                        },
                        "recipe": clean_ens_recipe,
                    }
                )

                hedged = rep.get("hedged_ensemble")
                if isinstance(hedged, dict) and hedged.get("hedged_model") in exp_map:
                    h_name = str(hedged["hedged_model"])
                    alpha = float(hedged.get("chosen_alpha", 0.5))
                    h_mult_info = hedged.get("multipliers") or {}
                    h_mult = h_mult_info.get("applied_multipliers") if h_mult_info.get("applied") else None
                    sub2_csv = Path(str(hedged.get("submission_csv", "")))
                    sub2_probs = SUBMISSIONS_ROOT / f"probs_{sub2_csv.stem}.npy" if sub2_csv.name else None

                    alpha_tag = f"{int(round(alpha * 100)):03d}"
                    runs.append(
                        {
                            "id": f"ensemble/{suite}__hedged_{alpha_tag}",
                            "label": f"{suite} Hedged Ensemble ({1 - alpha:.2f} Clean + {alpha:.2f} {h_name})",
                            "kind": "ensemble",
                            "suite": suite,
                            "arch": "ensemble_hedged",
                            "init": "pretrained",
                            "stage": "hedged_gamma",
                            "fold": None,
                            "status": "complete",
                            "clean_wf1": hedged.get("clean_oof_wf1"),
                            "clean_mf1": None,
                            "clean_acc": None,
                            "shifted_wf1": None,
                            "hard_shifted_wf1": None,
                            "ov_raw_wf1": hedged.get("overexposed_oof_wf1"),
                            "ov_restored_wf1": None,
                            "best_epoch": None,
                            "epochs_ran": None,
                            "train_time_sec": None,
                            "peak_vram_mb": None,
                            "has_history": False,
                            "has_live_diagnostics": False,
                            "has_clean_eval": True,
                            "has_ov_eval": True,
                            "has_test_preds": bool(sub2_probs and sub2_probs.exists()),
                            "has_condrestore_test": False,
                            "has_checkpoint": False,
                            "paths": {
                                "metrics": _rel(ens_path),
                                "test_probs": _rel(sub2_probs),
                            },
                            "recipe": {
                                "type": "hedged_blend",
                                "alpha": alpha,
                                "base_recipe": clean_ens_recipe,
                                "hedged_clean_probs": exp_map[h_name]["paths"]["clean_probs"],
                                "hedged_ov_probs": exp_map[h_name]["paths"]["ov_probs"],
                                "hedged_test_probs": exp_map[h_name]["paths"].get("test_probs"),
                                "multipliers": h_mult,
                            },
                        }
                    )
    return runs


def _discover_submissions() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not SUBMISSIONS_ROOT.exists():
        return items
    for csv_path in sorted(SUBMISSIONS_ROOT.glob("*.csv")):
        probs_npy = SUBMISSIONS_ROOT / f"probs_{csv_path.stem}.npy"
        items.append(
            {
                "id": f"submission/{csv_path.stem}",
                "name": csv_path.name,
                "csv_path": _rel(csv_path),
                "probs_path": _rel(probs_npy),
                "has_probs": probs_npy.exists(),
            }
        )
    return items


def _discover_probes() -> list[dict[str, Any]]:
    probes: list[dict[str, Any]] = []
    if not PROBES_DIR.exists():
        return probes
    for pjson in sorted(PROBES_DIR.glob("*.json")):
        try:
            data = _read_json(pjson)
        except Exception:
            continue
        counts = {"ok": 0, "info": 0, "warn": 0, "error": 0}
        for f in data.get("health_findings", []):
            sev = str(f.get("severity", "info"))
            counts[sev] = counts.get(sev, 0) + 1
        probes.append(
            {
                "probe_id": data.get("probe_id", pjson.stem),
                "run_id": data.get("run_id"),
                "family": data.get("family"),
                "arch": data.get("arch"),
                "stage": data.get("stage"),
                "fold": data.get("fold"),
                "img_size": data.get("img_size"),
                "timestamp": data.get("timestamp"),
                "device": data.get("device"),
                "probe_time_sec": data.get("probe_time_sec"),
                "clean_acc": (data.get("clean_probe") or {}).get("accuracy"),
                "clean_loss": (data.get("clean_probe") or {}).get("loss"),
                "overexposed_acc": (data.get("overexposed_probe") or {}).get("accuracy"),
                "effective_rank": (data.get("representation") or {}).get("effective_rank"),
                "effective_rank_ratio": (data.get("representation") or {}).get("effective_rank_ratio"),
                "early_to_late_grad_ratio": (data.get("param_summary") or {}).get("early_to_late_grad_ratio"),
                "has_overexposed_drift": bool(data.get("overexposed_drift")),
                "finding_counts": counts,
                "path": _rel(pjson),
            }
        )
    return probes


def discover_catalog(save: bool = True, catalog_path: Path = CATALOG_PATH) -> dict[str, Any]:
    """Scan all suites, OOFs, ensembles, checkpoints, submissions, probes, and LB entries."""
    clean_df, ov_df = load_clean_and_ov_splits()
    gt_counts = np.bincount(clean_df["label"].to_numpy(dtype=np.int64), minlength=NUM_CLASSES)
    gt_shares = gt_counts / float(max(1, len(clean_df)))

    test_count = 0
    if DEFAULT_TEST_CSV.exists():
        test_count = int(len(pd.read_csv(DEFAULT_TEST_CSV)))

    runs = _discover_ablation_suites() + _discover_overnight_suites()
    probes = _discover_probes()
    probe_by_run = {p["run_id"]: p["probe_id"] for p in probes if p.get("run_id")}
    for r in runs:
        r["probe_id"] = probe_by_run.get(r["id"])

    submissions = _discover_submissions()
    leaderboard = load_leaderboard()

    catalog: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "classes": [
            {
                "id": c,
                "name": CLASS_NAMES[c],
                "short_name": CLASS_SHORT_NAMES[c],
                "clean_count": int(gt_counts[c]),
                "clean_share": round(float(gt_shares[c]), 6),
            }
            for c in range(NUM_CLASSES)
        ],
        "dataset": {
            "n_clean": int(len(clean_df)),
            "n_overexposed": int(len(ov_df)),
            "n_test": test_count,
        },
        "suites": sorted({r["suite"] for r in runs}),
        "runs": runs,
        "submissions": submissions,
        "probes": probes,
        "leaderboard": leaderboard,
    }
    if save:
        write_json_atomic(catalog, catalog_path)
    return catalog


def _find_run(catalog: dict[str, Any], run_id: str) -> dict[str, Any]:
    for r in catalog.get("runs", []):
        if r["id"] == run_id:
            return r
    raise KeyError(f"Unknown run_id '{run_id}'.")


def _blend_weighted_arrays(arrays: list[np.ndarray], weights: list[float], mode: str) -> tuple[np.ndarray, np.ndarray | None]:
    blended = np.zeros_like(arrays[0], dtype=np.float64)
    for w, arr in zip(weights, arrays, strict=True):
        blended += float(w) * arr.astype(np.float64)
    if mode == "logit":
        return softmax_np(blended), blended
    return normalize_probs(blended), None


def _reconstruct_ensemble_oof(recipe: dict[str, Any], split: str) -> tuple[np.ndarray, np.ndarray | None]:
    rtype = recipe.get("type")
    if rtype == "weighted_blend":
        weights_map: dict[str, float] = recipe["weights"]
        names = list(weights_map.keys())
        weights = [weights_map[k] for k in names]
        mode = str(recipe.get("mode", "prob"))

        if split == "clean":
            logit_sources = recipe.get("clean_logits_sources") or {}
            use_logits = mode == "logit" and all(logit_sources.get(k) for k in names)
            if use_logits:
                arrs = [np.load(_abs(logit_sources[k])) for k in names]
                probs, logits = _blend_weighted_arrays(arrs, weights, mode="logit")
            else:
                prob_sources = recipe["clean_probs_sources"]
                arrs = [np.load(_abs(prob_sources[k])) for k in names]
                probs, logits = _blend_weighted_arrays(arrs, weights, mode="prob")
            mult = recipe.get("multipliers")
            if mult is not None:
                probs = normalize_probs(probs * np.asarray(mult, dtype=np.float64))
            return probs, logits

        if split == "overexposed":
            ov_sources = recipe.get("ov_probs_sources") or {}
            if not all(ov_sources.get(k) for k in names):
                raise FileNotFoundError("Overexposed OOF probabilities missing for one or more ensemble members.")
            arrs = [np.load(_abs(ov_sources[k])) for k in names]
            probs, _ = _blend_weighted_arrays(arrs, weights, mode="prob")
            return probs, None

        raise ValueError(f"Unsupported split '{split}' for ensemble.")

    if rtype == "hedged_blend":
        alpha = float(recipe["alpha"])
        base_probs, _ = _reconstruct_ensemble_oof(recipe["base_recipe"], split=split)
        if split == "clean":
            h_path = _abs(recipe["hedged_clean_probs"])
        elif split == "overexposed":
            h_path = _abs(recipe["hedged_ov_probs"])
        else:
            raise ValueError(f"Unsupported split '{split}' for hedged ensemble.")
        h_probs = normalize_probs(np.load(h_path))
        blended = normalize_probs((1.0 - alpha) * base_probs + alpha * h_probs)
        mult = recipe.get("multipliers")
        if split == "clean" and mult is not None:
            blended = normalize_probs(blended * np.asarray(mult, dtype=np.float64))
        return blended, None

    raise ValueError(f"Unknown ensemble recipe type '{rtype}'.")


def load_run_predictions(
    catalog: dict[str, Any],
    run_id: str,
    split: str = "clean",
) -> dict[str, Any]:
    """Load validation probabilities, optional logits, ground-truth labels, IDs, and metadata."""
    run = _find_run(catalog, run_id)
    clean_df, ov_df = load_clean_and_ov_splits()

    if run.get("recipe"):
        probs, logits = _reconstruct_ensemble_oof(run["recipe"], split=split)
        df = clean_df if split == "clean" else ov_df
        label_col = "label" if split == "clean" else "true_label"
        return {
            "run": run,
            "split": split,
            "probs": probs,
            "logits": logits,
            "y_true": df[label_col].to_numpy(dtype=np.int64),
            "ids": df["id"].tolist(),
            "sky_med": df["sky_med"].to_numpy(dtype=np.float64) if "sky_med" in df.columns else None,
            "std_gray": df["std_gray"].to_numpy(dtype=np.float64) if "std_gray" in df.columns else None,
        }

    paths = run.get("paths") or {}
    if run["kind"] == "single_fold":
        if split != "clean":
            raise ValueError(f"Single-fold ablation '{run_id}' only supports split='clean'.")
        p_rel = paths.get("clean_probs")
        if not p_rel:
            raise FileNotFoundError(f"No validation probabilities saved for '{run_id}'.")
        probs = normalize_probs(np.load(_abs(p_rel)))
        fold = int(run["fold"])
        sub = clean_df[clean_df["fold"] == fold].reset_index(drop=True)
        if len(probs) != len(sub):
            raise ValueError(f"Val count mismatch for '{run_id}': {len(probs)} vs {len(sub)}")
        return {
            "run": run,
            "split": "clean",
            "probs": probs,
            "logits": None,
            "y_true": sub["label"].to_numpy(dtype=np.int64),
            "ids": sub["id"].tolist(),
            "sky_med": sub["sky_med"].to_numpy(dtype=np.float64),
            "std_gray": sub["std_gray"].to_numpy(dtype=np.float64),
        }

    if run["kind"] == "stage3_oof":
        if split != "clean":
            raise ValueError(f"Stage 3 OOF '{run_id}' only supports split='clean'.")
        probs = normalize_probs(np.load(_abs(paths["clean_probs"])))
        return {
            "run": run,
            "split": "clean",
            "probs": probs,
            "logits": None,
            "y_true": clean_df["label"].to_numpy(dtype=np.int64),
            "ids": clean_df["id"].tolist(),
            "sky_med": clean_df["sky_med"].to_numpy(dtype=np.float64),
            "std_gray": clean_df["std_gray"].to_numpy(dtype=np.float64),
        }

    if run["kind"] == "overnight_fold":
        fold = int(run["fold"])
        if split == "clean":
            p_rel, l_rel = paths.get("clean_probs"), paths.get("clean_logits")
            sub = clean_df[clean_df["fold"] == fold].reset_index(drop=True)
            label_col = "label"
        elif split == "overexposed":
            p_rel, l_rel = paths.get("ov_probs"), paths.get("ov_logits")
            sub = ov_df[ov_df["matched_fold"] == fold].reset_index(drop=True)
            label_col = "true_label"
        else:
            raise ValueError(f"Unsupported split '{split}'.")
        if not p_rel:
            raise FileNotFoundError(f"No '{split}' probabilities saved for '{run_id}'.")
        probs = normalize_probs(np.load(_abs(p_rel)))
        logits = np.load(_abs(l_rel)) if l_rel else None
        return {
            "run": run,
            "split": split,
            "probs": probs,
            "logits": logits,
            "y_true": sub[label_col].to_numpy(dtype=np.int64),
            "ids": sub["id"].tolist(),
            "sky_med": sub["sky_med"].to_numpy(dtype=np.float64),
            "std_gray": sub["std_gray"].to_numpy(dtype=np.float64),
        }

    if run["kind"] == "overnight_oof":
        if split == "clean":
            p_rel, l_rel = paths.get("clean_probs"), paths.get("clean_logits")
            df = clean_df
            label_col = "label"
        elif split == "overexposed":
            p_rel, l_rel = paths.get("ov_probs"), None
            df = ov_df
            label_col = "true_label"
        else:
            raise ValueError(f"Unsupported split '{split}'.")
        if not p_rel:
            raise FileNotFoundError(f"No '{split}' OOF probabilities saved for '{run_id}'.")
        probs = normalize_probs(np.load(_abs(p_rel)))
        logits = np.load(_abs(l_rel)) if l_rel else None
        return {
            "run": run,
            "split": split,
            "probs": probs,
            "logits": logits,
            "y_true": df[label_col].to_numpy(dtype=np.int64),
            "ids": df["id"].tolist(),
            "sky_med": df["sky_med"].to_numpy(dtype=np.float64),
            "std_gray": df["std_gray"].to_numpy(dtype=np.float64),
        }

    raise ValueError(f"Unsupported run kind '{run['kind']}' for '{run_id}'.")


def load_test_predictions(
    catalog: dict[str, Any],
    target_id: str,
    variant: str = "raw",
) -> dict[str, Any]:
    """Load public test predictions ``(14736, 10)`` for a run, ensemble, or submission artifact."""
    test_df = pd.read_csv(DEFAULT_TEST_CSV)
    test_ids = test_df["id"].astype(str).tolist()

    # Check submissions first if prefixed with submission/
    for sub in catalog.get("submissions", []):
        if sub["id"] == target_id or sub["name"] == target_id:
            if sub.get("probs_path"):
                probs = normalize_probs(np.load(_abs(sub["probs_path"])))
                return {"id": sub["id"], "label": sub["name"], "probs": probs, "logits": None, "ids": test_ids, "variant": "raw"}
            raise FileNotFoundError(f"Submission '{target_id}' has no companion probability array.")

    run = _find_run(catalog, target_id)
    paths = run.get("paths") or {}

    if variant == "condrestore" and paths.get("test_probs_condrestore"):
        probs = normalize_probs(np.load(_abs(paths["test_probs_condrestore"])))
        return {"id": run["id"], "label": run["label"], "probs": probs, "logits": None, "ids": test_ids, "variant": "condrestore"}

    if paths.get("test_probs"):
        probs = normalize_probs(np.load(_abs(paths["test_probs"])))
        logits = np.load(_abs(paths["test_logits"])) if paths.get("test_logits") else None
        return {"id": run["id"], "label": run["label"], "probs": probs, "logits": logits, "ids": test_ids, "variant": "raw"}

    recipe = run.get("recipe")
    if recipe and recipe.get("type") == "weighted_blend":
        wmap = recipe["weights"]
        tsrc = recipe.get("test_probs_sources") or {}
        if all(tsrc.get(k) for k in wmap):
            arrs = [np.load(_abs(tsrc[k])) for k in wmap]
            probs, logits = _blend_weighted_arrays(arrs, [wmap[k] for k in wmap], mode="prob")
            return {"id": run["id"], "label": run["label"], "probs": probs, "logits": logits, "ids": test_ids, "variant": "raw"}

    raise FileNotFoundError(f"No public test predictions found for '{target_id}' (variant={variant}).")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``uv run build-diagnostics``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=CATALOG_PATH)
    args = parser.parse_args(argv)

    cat = discover_catalog(save=True, catalog_path=args.out)
    runs = cat["runs"]
    n_ckpt = sum(1 for r in runs if r.get("has_checkpoint"))
    n_ens = sum(1 for r in runs if r.get("kind") == "ensemble")
    print(
        f"[diagnostics] catalog built -> {args.out}\n"
        f"  suites={len(cat['suites'])} ({', '.join(cat['suites'])})\n"
        f"  runs={len(runs)} (ensembles={n_ens}, checkpoints={n_ckpt})\n"
        f"  submissions={len(cat['submissions'])}, probes={len(cat['probes'])}, leaderboard={len(cat['leaderboard'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
