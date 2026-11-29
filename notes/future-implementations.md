# Future Implementations & Experiment Backlog

Concrete, self-contained design specs for the next round of modeling, post-processing, and diagnostic experiments.

---

## 1. Model Soups, SWA, & Multi-Recipe Diversity (Bagging in Weight Space)
- **Weight-space Model Soups / EMA / SWA**:
  - Track an Exponential Moving Average (`EMA`, decay `0.999` or `0.9995`) of weights during Stage 2 fine-tuning, and/or average the top-$k$ checkpoints (e.g., last 3 cosine-tail epochs) per fold (**uniform soup** or greedy validation soup).
  - Delivers flatter minima and free generalization gains at **$0\times$ extra inference cost**.
- **Multi-recipe diversity**:
  - Pair clean-trained, sky-leveled, contrast-hedged, and higher-resolution runs of the same backbone so ensembling averages across preprocessing/resolution choices as well as architectures.

---

## 2. Regularized Level-2 Meta-Stacker (Nested-CV Gated)
- **Motivation**: Across our `281126` 5-model ensemble, **oracle accuracy is `92.18%`** (`2,769 / 3,004`) vs. `86.88%` for linear blending—indicating regime- and class-dependent signal that global scalar weights miss.
- **Meta-features per sample**:
  - Out-of-fold logits from all $M$ models ($M \times 10$ features)
  - Per-model & ensemble uncertainty: Shannon entropy $H(p)$, top-1 minus top-2 probability margin, cross-model probability/logit std per class
  - Per-image photometric/sharpness descriptors: `sky_med`, `sky_rgb_spread` ($\max_c \text{sky}_c - \min_c \text{sky}_c$), `laplacian_var` (blur proxy), center-to-border brightness ratio
- **Meta-learners to test**: heavily regularized `L2 LogisticRegression`, shallow dropout MLP, or depth-2/3 `LightGBM` / `CatBoost`.
- **Gate**: evaluate strictly via **outer 5-fold nested CV** (reusing `clean_folds.csv` splits); accept only if nested-CV Weighted F1 beats the best linear logit blend.

---

## 3. Class `0` ("Disturbed") Upstream Fixes
Empirical OOF log-prob analysis showed Class `0` FNs (`n=95`) are bimodal (`46.3%` genuine high-entropy ambiguity averaging `4.24` effective classes with Class `0` in top-3 `88.4%` of the time; `31.6%` ultra-high-confidence `≥ 0.85` errors with `median p(0)=0.030`), and a post-hoc low-confidence threshold fails nested CV (`0.8659 → 0.8660`). Upstream fixes:
1. **Audit residual label noise**: Inspect and resolve the ~30 high-confidence Class `0` errors and 3 conflicting `dup_group` pairs (`train_00713` vs `00854`, `train_00284` vs `01821`, `train_00944` vs `02152`) in the gallery app.
2. **Preserve faint outer tidal features**: Keep ViTs at **`252–336 px`** (instead of `224 px`) and apply gentle sky-leveling / residual contrast stretch so low-surface-brightness disturbances remain visible.
3. **Joint log-prob + entropy stacking**: Let the Level-2 meta-stacker (Section 2) jointly inspect the full 10-class log-prob vector (`0` vs `7`/`3`/`2`) and entropy rather than a brittle 1D threshold rule.

---

## 4. Soft, Shift-Safe Semi-Supervised Pseudo-Labeling
Naive hard pseudo-labeling risks confirmation bias (`6 ↔ 7` & under-predicting `0`) and locking onto the 60% public test distribution if the hidden 40% shifts. Use this 5-part recipe:
1. **Soft probabilistic targets**: Supervise the student with temperature-controlled soft targets $q_i = \text{softmax}(\bar{z}_i / T)$ ($T \in [1.0, 1.3]$) via KL / soft cross-entropy rather than hard argmax `0/1` targets, preserving inter-class uncertainty.
2. **Cross-architecture consensus filtering**: Gate on **both** high ensemble confidence **and** top-1 agreement / low inter-model std across diverse architectures (CNN + DINOv2 + EVA-02), rejecting corruption-specific false confidence (e.g., high `sky_spread` frames).
3. **Class-balanced per-class caps**: Easy classes (`2, 8, 9`) average `0.85–0.87` test confidence while hard classes (`0, 6, 7`) sit at `0.63–0.75`. Cap each class at `1.0–1.5×` its clean training class count (selecting highest-consensus samples per class, with a slightly lower confidence floor for `{0, 6, 7}` guarded by consensus).
4. **Asymmetric strong augmentation + downweighted loss (`w_pseudo = 0.25–0.35`)**: Generate teacher soft targets using clean 8× dihedral TTA, while feeding the student strongly perturbed views (360° rot, test-matched blur, exposure/gamma shifts, sensor noise, Mixup) at `w_pseudo = 0.30` vs. `1.0` for verified clean labels.
5. **Fold-aligned low-LR fine-tune + clean-anchored cooldown**: Use strictly fold-`k` teacher predictions for student fold `k` (keeping Clean & Overexposed OOF leak-free), run a cosine schedule at `0.5×` LR on `clean (1.0) + restored_overexposed (0.4) + soft_pseudo_test (0.3)`, and finish with **2–3 epochs of clean+hedged-only cooldown** at low LR so head priors/calibration stay anchored to ground truth.

---

## 5. Interpretability, Surroundings Robustness & Dynamic-Range Experiments
- **Attribution & Attention Diagnostics**:
  - Compute **Grad-CAM**, **SmoothGrad / Integrated Gradients**, and **DINOv2 CLS-to-patch attention rollout** on clean vs. blurred vs. overexposed images (especially Classes `0, 1, 5, 6, 7`).
  - Quantify how much gradient/attention mass falls on the outer border ring (unrelated background stars) vs. central core/bar and intermediate spiral arms/halo.
- **Background-Star Distractor Attenuation (Safe for `Class 1` & `Class 0`)**:
  - Avoid hard circular border masking (`Class 1: Gemelli` companions and `Class 0: Disturbed` outer tidal tails often extend outward).
  - Instead test **soft outer-ring background star suppression** (only beyond e.g. `r > 0.85 * R` or median-sky blending during training augmentation) + **dual global+central-crop feature pooling**, guided by Grad-CAM checks.
- **Pretraining-Friendly Dynamic-Range Lifting**:
  - Instead of replacing `[0, 1]` globally with strong `asinh` (which hurt `-3.8 pts` in `stage3d`), test **sky-leveled mild gamma** (`pow(0.85)` after subtracting sky median to `0.05`) or a **residual stretch** (`0.75 * x_skylevel + 0.25 * asinh(x_skylevel)`), boosting faint `0.04–0.14` outer arms without breaking pretrained ImageNet/CLIP feature statistics.
