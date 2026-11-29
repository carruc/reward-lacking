# Experiment & Progression Ledger (`Scratch → submission-281126`)

Chronological record of every modeling, preprocessing, augmentation, training, and ensembling change from initial from-scratch baselines (`fold0_screen`) to `submission-281126`, tracking both **step-by-step** and **cumulative** Validation Weighted F1 (`WF1`) and Public Leaderboard (`LB`) gains.

> **Metric convention**: Early screening (`Stage 0–3`) was measured on **Fold 0 Clean Val** (`n = 601`, 1× view) plus synthetic **Shifted / Hard-Shifted Val**; multi-fold runs (`Stage 3a 5-fold`, `submission-281126`) are measured on full **5-fold Clean OOF** (`n = 3,004`) and **leakage-free Overexposed OOF** (`n = 996`, relabeled to `matched_label`). Fold 0 runs `~+1.0 to +1.5 pts` more optimistic than full 5-fold OOF (`EffNetV2-S` Stage 3a: `0.8450` Fold 0 vs. `0.8276` 5-fold OOF).

---

## Master Chronological Progression

| # | Milestone / Intervention | Eval Scope | Clean WF1 | Step Δ (Clean) | Cumul Δ vs. Base | Robustness / OV WF1 | Public LB | LB Δ (Step / Cumul) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Cleaned dataset (`3,004 / 4,328`) + Scratch CNNs (`Stage 0`)** | Fold 0 (`601`) | `0.7399` *(DenseNet; EffNet `0.6921`, ConvNeXt `0.4732`)* | — | baseline | Shifted `0.5772` | — | — |
| 2 | **ImageNet-1K Pretraining + differential backbone/head LR (`Stage 0`)** | Fold 0 (`601`) | `0.7908` *(ConvNeXt; EffNet `0.7802`)* | **`+0.0509`** *(best→best; `+0.3176` ConvNeXt)* | `+0.0509` | Shifted `0.7268` (`+0.1496`) | — | — |
| 3 | **Geometric symmetries: H/V flips, `112 px` reflect pad, ±180° rot, ±6% shift, zoom `0.88–1.12` (`Stage 1`)** | Fold 0 (`601`) | `0.8352` *(ConvNeXt; EffNet `0.8243`)* | **`+0.0444`** *(EffNet `+0.0441`)* | `+0.0953` | Shifted `0.7247` (`EffNet 0.7026`) | — | — |
| 4 | **Light `GaussianBlur(k=5)` + `MixUp(0.3)` (`Stage 2`)** | Fold 0 (`601`) | `0.8361` *(EffNet; ConvNeXt `0.8243`)* | `+0.0118` *(on EffNet; `-0.0109` ConvNeXt)* | `+0.0962` | Shifted `0.7257` (`ConvNeXt 0.7349`) | — | — |
| 5 | **Strong test-matched `ColorJitter` + `GaussianBlur(k=7)`, drop `MixUp` (`Stage 3a`)** | Fold 0 (`601`) | `0.8450` *(EffNet; ConvNeXt `0.8365`)* | **`+0.0089`** *(vs. `Stage 2` EffNet)* | `+0.1051` | Shifted `0.8338` (`+0.1081`) / Hard `0.8215` | — | — |
| 6 | **Per-channel `16 px` outer-sky median leveling to `33/255` (`Stage 3e`) + 4× TTA → Sub #1** | Fold 0 (`601`) | `0.8519` *(EffNet; ConvNeXt `0.8409`)* | **`+0.0069`** *(vs. `Stage 3a` EffNet)* | **`+0.1120`** *(Fold 0)* | Shifted `0.8093` / Hard `0.8053` | **`0.8328`** | baseline |
| 7 | **5-Fold `Stage 3a` CNNs (`ConvNeXt-Tiny` `0.8315` + `EffNetV2-S` `0.8276`) weighted blend (`0.6/0.4`)** | 5-Fold OOF (`3,004`) | `0.8390` *(single best `0.8315`)* | `+0.0075` *(ensemble vs. single)* | OOF baseline | OV Raw `0.7834` / `0.8241` *(4× TTA cluster eval)* | — | — |
| 8 | **DINOv2-L/14 partial FT (`last 6 blocks`, `224 px`, `Stage 3a`)** | Fold 0 (`601`) | `0.8111` | — | — | Shifted `0.8065` / Hard `0.7927` | — | — |
| 9 | **4 Large Backbones (`ConvNeXt-L` `0.8519`, `DINOv2-L` `0.8467`, `EVA-02-L` `0.8363`, `Swin-L` `0.8216`) + 2-Stage LLRD + mild hedging + 8× TTA** | 5-Fold OOF (`3,004`) | `0.8519` *(best single: `ConvNeXt-L`)* | **`+0.0204`** *(vs. `ConvNeXt-Tiny` OOF `0.8315`)* | `+0.0204` *(single OOF)* | OV Raw `0.7470–0.7799` | — | — |
| 10 | *Ablation (rejected)*: **Focal Loss (`gamma=1.75`) on `ConvNeXt-L` Fold 0** | Fold 0 (`601`) | `0.8537` *(vs. CE `0.8579`)* | `-0.0042` *(dropped)* | — | OV Raw `0.7397` *(vs. `0.7803`)* | — | — |
| 11 | **Training-only Contrast-Restored Overexposed Hedging (`gamma`, `w=0.4`, `matched_label`) on `ConvNeXt-L`** | 5-Fold OOF (`3,004`) | `0.8568` | **`+0.0049`** *(vs. `ConvNeXt-L` Clean)* | **`+0.0253`** *(single OOF vs. #7)* | OV Raw **`0.8007`** (`+0.0337`) / Restored **`0.8461`** (`+0.0818`) | — | — |
| 12 | **Sub #2A: 4-Backbone Clean `opt_logit` Ensemble (`0.518 / 0.279 / 0.157 / 0.046`, 8× TTA)** | 5-Fold OOF (`3,004`) | `0.8649` *(nested CV `0.8621`)* | **`+0.0130`** *(vs. `ConvNeXt-L` Clean)* | **`+0.0259`** *(OOF vs. #7 ens)* | OV Raw `0.7861` / Restored `0.7741` | **`0.8555`** | **`+0.0227` / `+0.0227`** |
| 13 | **Sub #2B: Hedged Ensemble (`0.50` Clean Ensemble + `0.50` Hedged `ConvNeXt-L`, 8× TTA)** | 5-Fold OOF (`3,004`) | **`0.8659`** | **`+0.0010`** *(vs. Clean Ens)* | **`+0.0269`** *(OOF vs. #7 ens)* | OV Raw **`0.7977`** (`+0.0116`) / Restored **`0.8411`** (`+0.0670`) | **`0.8584`** | **`+0.0029` / `+0.0256`** |

---

## Section A — Fold 0 Screening: Scratch vs. Pretrained & Stages `0 → 1 → 2`

Source: `artifacts/ablations/fold0_screen/summary.csv` (`24` runs on Fold 0, `2,403` train / `601` clean val, `epochs=70` scratch / `35` pretrained).

| Architecture | Stage | Scratch WF1 | Pretrained WF1 | Pretrained Gain | Scratch Shifted WF1 | Pretrained Shifted WF1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `resnet50` | `stage0_clean` | `0.6965` | `0.7591` | `+0.0626` | `0.5983` | `0.4742` |
| `resnet50` | `stage1_geom` | `0.7800` | `0.7911` | `+0.0111` | `0.6481` | `0.6366` |
| `resnet50` | `stage2_mixup_blur` | `0.7745` | `0.8151` | `+0.0406` | `0.6276` | `0.7164` |
| `densenet121` | `stage0_clean` | `0.7399` | `0.7869` | `+0.0470` | `0.5772` | `0.6743` |
| `densenet121` | `stage1_geom` | `0.7690` | `0.8079` | `+0.0389` | `0.6078` | `0.6768` |
| `densenet121` | `stage2_mixup_blur` | `0.7977` | `0.8238` | `+0.0261` | `0.5393` | `0.7263` |
| `efficientnet_v2_s` | `stage0_clean` | `0.6921` | `0.7802` | `+0.0881` | `0.5916` | `0.6732` |
| `efficientnet_v2_s` | `stage1_geom` | `0.7977` | `0.8243` | `+0.0266` | `0.6881` | `0.7026` |
| `efficientnet_v2_s` | `stage2_mixup_blur` | `0.7990` | **`0.8361`** | `+0.0371` | `0.6951` | `0.7257` |
| `convnext_tiny` | `stage0_clean` | `0.4732` | `0.7908` | **`+0.3176`** | `0.4113` | `0.7268` |
| `convnext_tiny` | `stage1_geom` | `0.6046` | **`0.8352`** | **`+0.2306`** | `0.5026` | `0.7247` |
| `convnext_tiny` | `stage2_mixup_blur` | `0.5969` | `0.8243` | **`+0.2274`** | `0.5392` | `0.7349` |

**Key takeaway**: ImageNet initialization beat training from scratch in **12 / 12** controlled comparisons (`2×` faster convergence), and full `E(2)` geometric symmetries (`stage1_geom`) gave the single largest augmentation leap (`+4.4 pts` on `EffNetV2-S` and `ConvNeXt-Tiny`).

---

## Section B — Stage 3 Ablations, 5-Fold Small CNNs, & DINOv2 Prototype

Sources: `artifacts/ablations/fold0_stage3/summary.csv`, `artifacts/ablations/stage3_5fold/summary.csv`, `artifacts/ablations/stage3_5fold/oof_summary.json`, `artifacts/ablations/dinov2/summary.csv`.

1. **Stage 3 Fold 0 Recipe Ablations (`pretrained`, `40 epochs`)**:
   - `stage3a_photo` (`ColorJitter` + `GaussianBlur`, no MixUp): `EffNetV2-S` **`0.8450`** (Shifted `0.8338`, Hard `0.8215`), `ConvNeXt-Tiny` **`0.8365`** (Shifted `0.7954`, Hard `0.7932`).
   - `stage3b_photo_mixup` (adding `MixUp(0.3)` on top of heavy jitter): hurt both models (`EffNetV2-S` `0.8305`, `-0.0145`; `ConvNeXt-Tiny` `0.8277`, `-0.0088`).
   - `stage3e_skylevel_photo` (adding `16 px` outer-sky median leveling to `33/255`, no MixUp): lifted Clean Fold 0 on both (`EffNetV2-S` **`0.8519`**, `+0.0069` → **Submission #1 LB `0.8328`**; `ConvNeXt-Tiny` **`0.8409`**, `+0.0044`; also won Fold 1 `0.8515` vs `0.8483` for `ConvNeXt-Tiny`).
   - `stage3d_asinh_mixup` (global `asinh(3.0)` stretch): rejected (`EffNetV2-S` `0.8141`, `ConvNeXt-Tiny` `0.8128`, `-3.1 to -3.8 pts`).
2. **5-Fold `stage3a_photo` OOF (`n = 3,004`, 1× OOF)**:
   - `convnext_tiny`: **`0.8315`** Clean WF1 (`0.8201` Macro F1, `0.8349` Acc).
   - `efficientnet_v2_s`: **`0.8276`** Clean WF1 (`0.8085` Macro F1, `0.8329` Acc).
   - `Equal (0.5 / 0.5)`: **`0.8389`** | `Weighted (0.6 / 0.4)`: **`0.8390`** (`+0.0075` over best single).
3. **DINOv2 Partial Fine-Tune Prototype (`vit_large_patch14_reg4_dinov2`, Fold 0, last 6 blocks unfrozen, `stage3a_photo`)**:
   - `0.8111` Clean WF1 (`0.8065` Shifted, `0.7927` Hard-Shifted) — confirmed that freezing early/mid blocks underperformed full LLRD fine-tuning (`0.8454` on Fold 0 in the overnight pipeline, **`+0.0343`**!).

---

## Section C — `submission-281126` Multi-Backbone Pipeline (`8× TTA`, 5-Fold OOF)

Sources: `artifacts/overnight_281126/summary.md`, `focal_ablation.json`, `hedging_ablation.json`, `ensemble_report.json`.

| Model / Experiment | Clean OOF WF1 | Clean Macro F1 | Clean Acc | Raw OV OOF WF1 | Restored OV OOF WF1 | Blend Weight (Sub 1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `convnext_large__ce__clean` (`256 px`) | `0.8519` | `0.8294` | `0.8552` | `0.7670` | `0.7643` | `0.5184` |
| `dinov2_vitl14__ce__clean` (`224 px`) | `0.8467` | `0.8288` | `0.8512` | `0.7470` | `0.7403` | `0.2786` |
| `eva02_large__ce__clean` (`224 px`) | `0.8363` | `0.8177` | `0.8422` | `0.7799` | `0.7782` | `0.1573` |
| `swin_large__ce__clean` (`224 px`) | `0.8216` | `0.8029` | `0.8266` | `0.7791` | `0.7695` | `0.0458` |
| `convnext_large__ce__hedged_gamma` (`256 px`) | **`0.8568`** | **`0.8387`** | **`0.8599`** | **`0.8007`** | **`0.8461`** | *(0.50 in Sub 2)* |
| **Clean 4-Backbone Ensemble (`opt_logit`)** | **`0.8649`** | `0.8488` | `0.8685` | `0.7861` | `0.7741` | Nested CV `0.8621` |
| **Hedged Ensemble (`0.50` Clean + `0.50` Hedged)** | **`0.8659`** | **`0.8511`** | **`0.8688`** | **`0.7977`** | **`0.8411`** | Agreement w/ Sub 1: `98.29%` |

- **What did not make the cut**:
  - **Focal Loss (`gamma=1.75`)** on `ConvNeXt-Large` Fold 0: `0.8537` vs. CE `0.8579` (`-0.0042`; `{0, 6, 7}` mean F1 `0.6970` vs. `0.7161`).
  - **Per-class probability multipliers**: Rejected by 5-fold nested CV on both ensembles (Clean: `0.8649` raw vs. `0.8641` Powell / `0.8622` Nelder-Mead; Hedged: `0.8659` raw vs. `0.8615` Powell / `0.8626` Nelder-Mead).

---

## Section D — Public Leaderboard Submission Ledger

| Submission | Date | Branch / Commit | Description | Local CV WF1 | Public LB | Δ vs. Sub #1 |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| **Sub #1** | 2026-11-26 | `submission-26-11-26` (`07e562c`) | `EfficientNetV2-S` (`stage3e_skylevel_photo`, Fold 0, 4× TTA) | `0.8519` *(Fold 0)* | **`0.8328`** | — |
| **Sub #2A** | 2026-11-28 | `submission-281126` (`9e8d3c5`) | Clean 4-Backbone `opt_logit` Ensemble (`8× TTA`) | `0.8649` *(5-fold OOF)* | **`0.8555`** | **`+0.0227`** |
| **Sub #2B** | 2026-11-28 | `submission-281126` (`9e8d3c5`) | Hedged Ensemble (`0.50` Clean Ens + `0.50` Hedged `ConvNeXt-L`, `8× TTA`) | **`0.8659`** *(5-fold OOF)* | **`0.8584`** | **`+0.0256`** |
| *Next (Template)* | *TBD* | *TBD* | *Colab hedged multi-res backbones + soft pseudo-labeling + conditional TTA restore* | *TBD* | *TBD* | *TBD* |
