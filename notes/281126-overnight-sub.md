# Submission #2 (`submission-281126`) — Multi-Backbone Cross-Architecture & Hedged Ensembles

End-to-end 5-fold pipeline executed overnight on RTX 4060 Laptop GPU (8 GB VRAM) in `17.83h` (`model/overnight/`), lifting 5-fold Clean OOF Weighted F1 from `0.8390` (`submission-26-11-26`) to **`0.8649`** (clean ensemble) and **`0.8659`** (hedged ensemble, `+0.0269` WF1 over the previous submission).

## 1. Validation & Leakage-Free Splits

- **Clean CV (`n=3,004`)**: Kept existing 5-fold `StratifiedGroupKFold` splits in `artifacts/dataset/clean_folds.csv` (excluding `327` `alien`, `996` `overexposed_duplicate`, and `1` `blank`).
- **Overexposed CV (`n=996`)**: Built `artifacts/dataset/overexposed_folds.csv` from `overexposed_duplicate` rows joined on `matched_id` to `clean_folds.csv`. Because all `996` overexposed copies have swapped raw labels (`2↔3`, `5↔6`, `0→3`), both Overexposed CV evaluation and training-only hedging use `true_label = matched_label` and fold alignment `matched_fold` (`0` validation leakage).
- **Contrast Restoration**: `ContrastRestorePreprocess` (`model/overnight/transforms.py`) applies sky-anchored multiplicative exposure normalization + mild gamma (`pow(1.05)`, MAE vs clean `0.0238`) or `arcsinh(1.5)` (`0.0370`) only when border sky median `> 42/255`.

## 2. Pipeline & Regularization

- **Geometric**: H/V flips (`p=0.5`), `112 px` reflect pad, full ±180° rotation, ±10% translation, `0.90–1.10` isotropic zoom (no random crops, no CutMix).
- **Regularization & Hedging**: Label smoothing (`0.08`), Mixup (`alpha=0.3`, `p=0.5`), DropPath (`0.2`), Dropout (`0.2`), AdamW (`wd=0.05` excl. 1D/biases/pos-embeds), plus low-prob photometric hedging (exposure/gamma `p=0.20`, Poisson+Gaussian sensor noise `p=0.20`, GaussianBlur `p=0.15`, ColorJitter `p=0.15`).
- **Schedule & TTA**: Stage 1 (`3` frozen head-warmup epochs at `lr=1e-3`) → Stage 2 (`15` unfreeze-all epochs, `2`-ep warmup + cosine annealing, `patience=5`, LLRD `0.80`–`0.85`, `bs=16 × grad_accum=2`, `bf16` AMP, grad checkpointing). All OOF and test (`14,736` images) predictions use 8× dihedral ($D_4$) TTA.

## 3. 5-Fold Baselines & Ablations (8× TTA OOF)

| Model / Experiment | Backbone | Loss | Hedged | Clean OOF WF1 | Macro F1 | Clean Acc | Raw OV WF1 | Restored OV WF1 | Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `convnext_large__ce__hedged_gamma` | `convnext_large_mlp` (`256px`) | CE | yes | **0.8568** | 0.8387 | 0.8599 | **0.8007** | **0.8461** | 124.1m |
| `convnext_large__ce__clean` | `convnext_large_mlp` (`256px`) | CE | no | **0.8519** | 0.8294 | 0.8552 | 0.7670 | 0.7643 | 98.2m |
| `dinov2_vitl14__ce__clean` | `vit_large_patch14_reg4_dinov2` (`224px`) | CE | no | **0.8467** | 0.8288 | 0.8512 | 0.7470 | 0.7403 | 140.5m |
| `eva02_large__ce__clean` | `eva02_large_patch14_448` (`224px`) | CE | no | **0.8363** | 0.8177 | 0.8422 | 0.7799 | 0.7782 | 165.6m |
| `swin_large__ce__clean` | `swin_large_patch4_window7_224` (`224px`) | CE | no | **0.8216** | 0.8029 | 0.8266 | 0.7791 | 0.7695 | 85.8m |

- **Focal Loss Ablation (Fold 0 on `convnext_large`)**: Focal (`gamma=1.75`) scored `0.8537` Clean WF1 (`0.6970` mean F1 on `{0, 6, 7}`) vs CE `0.8579` (`0.7161` on `{0, 6, 7}`), so CE won and Focal was stopped after Fold 0.
- **Hedging Ablation (`convnext_large__ce__hedged_gamma`)**: Adding fold-aligned contrast-restored overexposed samples (`sample_weight=0.4`) improved Clean OOF WF1 by **`+0.0049`** (`0.8519 → 0.8568`) and raw Overexposed OOF WF1 by **`+0.0337`** (`0.7670 → 0.8007`; `0.8461` restored).

## 4. Ensembling, Nested-CV Multipliers & Final Submissions

- **Cross-Architecture Blend (`opt_logit`)**: Logit weights `0.5184` `convnext_large`, `0.2786` `dinov2_vitl14`, `0.1573` `eva02_large`, `0.0458` `swin_large` reached **`0.8649` Clean OOF WF1** (`0.8488` Macro F1, `0.8685` Acc; `0.8621` outer 5-fold nested CV vs `0.8583` equal logit / `0.8561` equal prob) and **`0.7861` Overexposed OOF WF1**.
- **Per-Class Multipliers (5-Fold Nested CV)**: Rejected for both submissions to prevent overfitting:
  - Clean ensemble: raw `0.8649` vs Powell nested-CV `0.8641` vs Nelder-Mead nested-CV `0.8622` (`applied=False`).
  - Hedged ensemble: raw `0.8659` vs Powell nested-CV `0.8615` vs Nelder-Mead nested-CV `0.8626` (`applied=False`).
- **Stretch Step 13 (KD + Pseudo-Labeling)**: Auto-skipped at elapsed `17.83h` (`> 16.0h` `--stretch-budget-hours`).

### Exported Verified Submissions (`14,736` rows each)

1. **Submission 1 — Clean Cross-Architecture Ensemble**: `artifacts/submissions/sub_281126_clean_ensemble.csv` (`Clean OOF WF1 = 0.8649`, `Overexposed OOF WF1 = 0.7861`).
   - Per-class Clean OOF F1: `{0: 0.5390, 1: 0.9196, 2: 0.9363, 3: 0.9149, 4: 0.8257, 5: 0.8950, 6: 0.7986, 7: 0.7866, 8: 0.9240, 9: 0.9485}`.
2. **Submission 2 — Hedged Ensemble**: `artifacts/submissions/sub_281126_hedged_ensemble.csv` (`0.50` Clean Ensemble + `0.50` `convnext_large__ce__hedged_gamma`; **`Clean OOF WF1 = 0.8659`**, **`Overexposed OOF WF1 = 0.7977`**, `98.29%` prediction agreement with Submission 1).
