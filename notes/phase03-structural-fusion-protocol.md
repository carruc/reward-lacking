# Phase 03 protocol — structural classification and RGB + structural fusion (pre-registered)

Written **before** any M01–M04 result was computed. Results are reported against these criteria unchanged.

## Data and folds
- Training pool: train images minus annotated aliens, verified overexposed duplicates and blank frames (the 5 unconfirmed alien
  candidates stay in, as in the official folds).
- Folds: official `artifacts/dataset/clean_folds.csv` aligned by id with its SHA-256 printed, if present; otherwise **PROVISIONAL**
  5-fold `StratifiedGroupKFold(seed=42)` over border-ring near-duplicate groups.
- Overexposed copies (996, label = matched original's label) belong to the group/fold of their matched original; they are never trained
  on and are scored only by the model whose training folds exclude that original.
- Nothing is fitted on test images.

## Models (linear probes / small MLP on fixed features; no backbone fine-tuning)
| ID | Inputs | Classifier |
|---|---|---|
| M01 | 35 structural features | StandardScaler → multinomial LR |
| M02 | exposure-robust structural features (Spearman ρ ≥ 0.90 between overexposed copy and original, computed per outer fold on training-fold pairs only) | StandardScaler → LR |
| M03 | frozen ImageNet-1k embeddings: ConvNeXt-T, ResNet-50, both concatenated | StandardScaler → PCA(256) → LR; also MLP on both |
| M04 | M03 inputs + 35 structural features (embeddings: scaler → PCA(256); structural: scaler; concatenated) | LR; also MLP on both + struct |

All scaling, PCA, feature selection and hyperparameters (LR `C`, MLP `alpha`) are fitted inside each outer training fold; hyperparameters
by a 3-fold group-aware inner CV on weighted F1. MLP: one hidden layer of 256, early stopping on a split of the training fold.

## Evaluation
- Subsets: clean OOF; 996 overexposed copies; validation images with synthetic Gaussian blur σ = 1 and σ = 2 px.
- Metrics: weighted F1 (primary), macro F1, per-class F1, confusion matrices; paired per-fold differences; paired image-level bootstrap
  (2,000 resamples) 95 % CI of the OOF WF1 difference.
- Error recovery: among clean images the RGB-only model gets wrong, fraction the fused model gets right, versus the reverse.
- Feature-family ablation on M01 (each family alone, each family removed): geometry, radial profile, CAS, Gini/M20, gradient, Fourier.
- Invariance: prediction agreement and WF1 under exact transforms (90° rotation) vs approximate ones (45° rotation, reflect padding).

## Acceptance criteria (fixed in advance)
- **Primary (fusion worth further investment):** M04-LR (both backbones + structural) vs M03-LR (both backbones) on clean OOF:
  mean paired per-fold ΔWF1 ≥ +0.005, Δ > 0 in ≥ 4/5 folds, and bootstrap 95 % CI lower bound > 0.
- **Secondary (no robustness cost):** on the overexposed and both blurred subsets, ΔWF1 ≥ −0.005.
- **Supporting:** the same direction for the per-backbone pairs and for MLP fusion vs RGB-only MLP.
- Structural-only (M01/M02) results are reported for information; they are not acceptance criteria.

A primary-criterion failure is reported as a negative result; criteria are not altered after seeing results.

---

# Results (added after execution; criteria above unchanged) — PROVISIONAL folds

Executed notebook: `notebooks/5-StructuralFusion.ipynb`. Pool 3,004; 996 overexposed copies; provisional 5-fold group-aware folds.

| Model | Clean WF1 | Macro F1 | Overexposed | Blur σ=1 | Blur σ=2 | rot90 | rot45 |
|---|---|---|---|---|---|---|---|
| M01 struct-all LR | 0.633 | 0.617 | 0.441 | 0.543 | 0.443 | 0.633 | 0.631 |
| M02 struct-robust LR | 0.541 | 0.516 | 0.469 | 0.462 | 0.400 | 0.541 | 0.540 |
| M03a ConvNeXt LR | 0.589 | 0.561 | 0.477 | 0.501 | 0.391 | 0.571 | 0.577 |
| M03b ResNet LR | 0.533 | 0.496 | 0.454 | 0.248 | 0.160 | 0.514 | 0.476 |
| M03c both LR | 0.577 | 0.543 | 0.418 | 0.318 | 0.201 | 0.558 | 0.548 |
| M03d both MLP | 0.565 | 0.541 | 0.397 | 0.340 | 0.179 | 0.543 | 0.525 |
| M04a ConvNeXt+struct LR | **0.655** | **0.627** | 0.482 | **0.545** | **0.482** | **0.637** | 0.631 |
| M04b ResNet+struct LR | 0.602 | 0.560 | **0.492** | 0.315 | 0.187 | 0.593 | 0.556 |
| M04c both+struct LR | 0.625 | 0.591 | 0.472 | 0.371 | 0.257 | 0.621 | 0.595 |
| M04d both+struct MLP | 0.591 | 0.551 | 0.426 | 0.374 | 0.186 | 0.577 | 0.560 |

- **Primary: met.** M04c − M03c = +0.048 per fold (5/5), bootstrap 95 % CI [+0.037, +0.058].
- **Secondary: met.** Overexposed +0.054, blur σ=1 +0.053, σ=2 +0.055.
- **Supporting: same direction.** ConvNeXt +0.065 (5/5), ResNet +0.070 (5/5), MLP +0.026 (4/5, CI [+0.011, +0.043]).
- **Caveat:** structural-only M01 beats every frozen-RGB probe and the pre-registered fused M04c. The baseline is a weak frozen probe
  (fine-tuned team models ≈ 0.85), so these gains do not transfer automatically to a fine-tuned RGB model.
- Feature families (structural-only LR): Fourier is strongest alone (0.465) and its removal costs most (−0.038 struct-only, −0.014 fused);
  CAS (−0.007) and gradient (−0.004) also matter in fusion; geometry, radial and Gini/M20 are largely redundant once embeddings are present.
- Exposure-robust screening kept 17–19 features per fold; always dropped: asymmetry, Gini, M20, grad_spiral, inner profile ratios and
  inner/outer-band Fourier terms.
- Invariance: rot90 structural features differ by ≤ 0.004 (numerical) and predictions agree 100 %; rot45 91–92 %. Frozen CNN probes
  agree only 60–71 % (rot90) / 56–69 % (rot45).
- Error recovery (LR, both backbones): 1,244 RGB errors; fusion recovers 202, breaks 61 (net +141); structural-only is right on 592.
- Negative/limiting: M02 vs M01 costs −0.092 clean WF1 for +0.029 on overexposed copies; MLP < LR; class 0 F1 ≈ 0.2–0.3
  everywhere; M01 selected the largest C in the pre-declared grid in all folds (not extended retroactively).

**Interpretation (approved 2026-11-30):** these results justify further investigation, but the improvement is over *weak frozen RGB
baselines* and must **not** be read as an improvement over the team's fine-tuned models. That comparison is Phase 04
(`notes/phase04-finetuned-fusion-protocol.md`).
