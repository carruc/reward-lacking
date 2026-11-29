# Next-Wave Colab Plan (`A100` / `L4` High-Compute Regime)

> **Status**: Drafted for discussion (`colab` CLI is installed at `/home/carruc/.local/bin/colab` and OAuth-authenticated; `colab sessions` verified ready with 0 active sessions).

Given the extreme data-to-compute asymmetry (`~3,004` clean labeled training images vs. `14,736` test images), Colab GPU credits let us operate in the **high-compute / data-scarce regime**: remove `224 px` downscaling bottlenecks, hedge every backbone family, run soft shift-safe semi-supervised self-training, and extract weight-space & meta-stacking gains without sacrificing CV hygiene.

---

## Step 1: Data Audit & Residual Label Cleanup (Local / Gallery)
1. Use the updated gallery app (`overexposed` + `alien` filters) to audit the **3 conflicting `dup_group` pairs** in `artifacts/dataset/clean_folds.csv`:
   - `train_00713` (`2`) vs. `train_00854` (`0`)
   - `train_00284` (`7`) vs. `train_01821` (`9`)
   - `train_00944` (`2`) vs. `train_02152` (`6`)
2. Spot-check the **~30 ultra-high-confidence (`max_prob ≥ 0.85`) Class `0` False Negatives** (`median p(0) = 0.030`) to determine whether to exclude or re-tag clearly mislabeled frames before retraining (while tracking impact strictly against the original clean folds for apples-to-apples comparison).

---

## Step 2: Hedge & Upgrade All 4+ Backbones on Colab (`A100` / `L4`)
Run all 5 folds with gradient checkpointing **off** (larger batch sizes, `~6–12×` faster) and native/upscaled internal resolutions from raw `256×256` inputs:
1. **`ConvNeXt-Large`** (`convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320`): `256×256` (plus test `320×320` ablation), hedged (`sample_weight=0.4`, contrast-restored overexposed).
2. **`DINOv2-L/14 (reg)`** (`vit_large_patch14_reg4_dinov2.lvd142m`): upgrade from `224×224` (`256` tokens) → **`252×252`** (`324` tokens) or **`336×336`** (`576` tokens), hedged.
3. **`EVA-02-Large`** (`eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`): upgrade from `224×224` → **`336×336`**, hedged.
4. **`Swin-Large-window12`** (`swin_large_patch4_window12_384.ms_in22k_ft_in1k`): **`384×384`**, hedged (and/or **`ConvNeXtV2-Large`** FCMAE-pretrained `256×256` for CNN pretraining diversity: CLIP vs. FCMAE).
5. **Upgrades applied per run**:
   - **Test-calibrated photometric hedging**: raise blur (`p=0.25–0.30`, `σ=0.3–2.0`), dim exposure (`gain` down to `0.60`), and hue jitter (`0.25`, `p=0.25`) to close the remaining `-0.75 pt` CV→LB generalization gap.
   - **Sky-leveling / mild dynamic-range ablation**: test `SkyLevelPreprocess` + mild gamma (`0.85`) / residual stretch (`0.75·linear + 0.25·asinh`) on Fold 0 first before scaling to 5 folds.
   - **Weight-space averaging (EMA / Model Soups)**: track EMA weights and/or top-3 cosine-tail checkpoints per fold at zero extra inference cost.

---

## Step 3: Conditional Inference-Time Contrast Restoration & TTA
- During 8× (or 16× with slight scale/center jitter) dihedral TTA test inference, evaluate enabling **`ContrastRestorePreprocess` (`sky > 42/255`, strict no-op on normal-exposure frames)**.
- Empirical motivation: on our `281126` hedged ensemble, inference-time restoration jumped Overexposed OOF from **`0.7977 → 0.8411` (`+4.34 pts`**, lifting `5: BarredSpiral` accuracy from `0.448 → 0.638`)—essential insurance if the hidden 40% test split is overexposed.

---

## Step 4: Soft, Shift-Safe Semi-Supervised Self-Training & Cross-Arch KD
- Run **soft, consensus-filtered, class-balanced pseudo-labeling** on the `14,736` unlabeled test images (details in [future-implementations.md](file:///home/carruc/repos/reward-lacking/notes/future-implementations.md)) using **only fold-`k` teacher predictions** for student fold `k` (`0` OOF leakage), `w_pseudo = 0.25–0.35`, asymmetric strong augmentation, and a 2–3 epoch clean+hedged-only cooldown.
- Run **cross-architecture KD** (`T=3.0`, distilling the full multi-backbone ensemble into hedged CNN/Swin students).

---

## Step 5: Interpretability & Nested-CV Meta-Stacking
1. **Attribution diagnostics** (Grad-CAM, SmoothGrad / Integrated Gradients, DINOv2 CLS attention rollout) on clean, blurred, dim/overexposed, and Class `0`/`1`/`6`/`7` samples to verify attention on galaxy core/arms/tidal tails vs. border/background stars.
2. **Level-2 regularized meta-stacking** over OOF logits + uncertainty/entropy + image metadata (`sky_med`, `sky_rgb_spread`, `laplacian_blur`), strictly accepted **only if** outer 5-fold nested CV beats simple logit blending.
