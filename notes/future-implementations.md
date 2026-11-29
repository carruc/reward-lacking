# Future Implementations & Experiment Backlog

Concrete, self-contained design specs for the next round of modeling, post-processing, and diagnostic experiments.

---

## 1. High-Compute Diversity, Resolution Scaling, & Weight-Space Soups
- **Higher native / upscaled ViT & Swin resolutions**:
  - Run `252–384 px` inputs for ViTs/Swins (e.g., `DINOv2-L/14 @ 252/336 px`, `EVA-02-L @ 336 px`, `Swin-L-window12 @ 384 px`) instead of losing `23.4%` of pixels downscaling `256 → 224 px`.
- **Pretraining & hedging diversity across all architectures**:
  - Add **`ConvNeXtV2-Large`** (self-supervised FCMAE pretraining vs. CLIP/DINOv2/MIM).
  - Train **5-fold hedged variants** across all `4–5` backbones (`ConvNeXt-Large`, `ConvNeXtV2-Large`, `DINOv2-L/14`, `EVA-02-L`, `Swin-Large`) rather than hedging only `ConvNeXt-Large`.
- **Weight-space Model Soups / EMA / SWA**:
  - Track an Exponential Moving Average (`EMA`, decay `0.999` or `0.9995`) of weights during Stage 2 fine-tuning, and/or average the top-$k$ checkpoints (e.g., last 3 cosine-tail epochs) per fold (**uniform soup** or greedy validation soup).
  - Delivers flatter minima and free generalization gains at **$0\times$ extra inference cost**.
- **Multi-recipe diversity**:
  - Pair clean-trained, sky-leveled, contrast-hedged, and higher-resolution runs of the same backbone so ensembling averages across preprocessing/resolution choices as well as architectures.
- **Nested-CV hyperparameter discipline**:
  - Because hyperparameter search also overfits small $N = 3{,}004$, enforce **nested 5-fold CV** as the strict anti-overfitting gate for every blend, stacker, and post-processing knob.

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
4. **Asymmetric strong augmentation + downweighted loss (`w_pseudo = 0.25–0.35`)**: Generate teacher soft targets using multi-teacher clean 8× dihedral TTA (fold-by-fold consensus across backbones), while feeding the student strongly perturbed views (360° rot, test-matched blur, exposure/gamma shifts, sensor noise, Mixup) at `w_pseudo = 0.30` vs. `1.0` for verified clean labels; also evaluate multi-teacher KD loops (`Noisy Student` / `KD`) across all 5 folds.
5. **Fold-aligned low-LR fine-tune + clean-anchored cooldown**: Use strictly fold-`k` teacher predictions for student fold `k` (keeping Clean & Overexposed OOF leak-free), run a cosine schedule at `0.5×` LR on `clean (1.0) + restored_overexposed (0.4) + soft_pseudo_test (0.3)`, and finish with **2–3 epochs of clean+hedged-only cooldown** at low LR so head priors/calibration stay anchored to ground truth.

---

## 5. Interpretability, Surroundings Robustness & Dynamic-Range Experiments
- **Attribution & Attention Diagnostics (Run First Before Changing Geometry)**:
  - **Grad-CAM on `ConvNeXt-Large`** (`stages[-1]` spatial feature maps $\mathbf{A} \in \mathbb{R}^{C \times 8 \times 8}$): compute $\text{ReLU}(\sum_c \alpha_c A_c)$ where $\alpha_c = \text{mean}_{h,w}(\partial y_{\text{pred}} / \partial A_c)$, checking whether the CNN fires on central bar/arms vs. corner stars or borders across clean, shifted/blurred, and overexposed slices (especially Classes `0, 1, 5, 6, 7`).
  - **SmoothGrad / Input Integrated Gradients**: average $\|\nabla_x y_c\|$ over `15–20` noisy copies of $x$ for crisp pixel-level sensitivity maps, directly measuring the fraction of gradient energy in the outer `16 px` border vs. central core vs. halo.
  - **ViT Attention Rollout (`DINOv2-L/14` / `EVA-02-L`)**: multiply `(0.5·I + 0.5·A_l)` sequentially across the `24` self-attention layers (explicitly separating out DINOv2's `4` register tokens) to verify whether `[CLS]` aggregates galaxy patch tokens vs. offloading signal onto background patches.
- **Surroundings Suppression & Multi-Scale Pooling (Safe for `Class 1` & `Class 0`)**:
  - Run Grad-CAM / ViT attention diagnostics first to verify whether background stars actually receive gradient/attention.
  - Avoid hard circular border masking (`Class 1: Gemelli` companions and `Class 0: Disturbed` outer tidal tails often extend outward).
  - **Soft outer-ring attenuation / star-distractor augmentation**: during training, randomly sample small `8–16 px` sky patches from the outer corners or gently fade only the outermost radial ring ($r > 0.85\,R_{\max}$) toward the per-channel sky median—preserving companions inside $0.85\,R$ while teaching the net not to depend on corner stars.
  - **Multi-scale dual pooling (Global + Center Crop)**: feed a global `256×256` branch (for companions/tidal tails) concatenated or ensembled with a central `~176×176` crop branch (for bar/bulge/inner spiral tightness `5 vs 6 vs 7`).
- **Pretraining-Friendly Dynamic-Range Lifting (Faint `0.04–0.14` Arms & Tidal Tails)**:
  - Instead of replacing `[0, 1]` globally with strong `asinh` (which broke ImageNet priors and dropped `-3.8 pts` in `stage3d`):
    - **Sky-leveled mild gamma**: subtract per-channel outer-sky median down to a low floor (e.g., `15/255`), then apply gentle `pow(0.85)` (boosts `0.08 → 0.117`, `+46%` faint-arm contrast, while barely touching midtones/cores).
    - **Residual stretch**: blend `(1 - λ) * x_skylevel + λ * asinh(x_skylevel)` with small `λ ∈ [0.15, 0.30]` as a smooth skip-connection back to natural linear intensities.
    - **Dual-channel / multi-recipe ensemble**: keep one clean-linear model and pair it with a sky-leveled mild-gamma model so different brightness regimes specialize without hurting ensemble calibration.
