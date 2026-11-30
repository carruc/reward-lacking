# Phase 02 (preparation): noisy-label utilities and structural features

Status: **utilities and provisional analyses only.** The team's official `clean_folds.csv` is not yet available, so no number here is an
official cross-validation result. `notebooks/3-LabelNoise.ipynb` switches to the official folds automatically (aligned by id, hash
printed) as soon as `artifacts/dataset/clean_folds.csv` exists.

## A. Noisy-label detection — `eval/label_noise.py`, `tests/test_label_noise.py`, `notebooks/3-LabelNoise.ipynb`
- Inputs: frozen, general-purpose ImageNet-1k embeddings (ConvNeXt-T `convnext_tiny.fb_in1k`, ResNet-50 `resnet50.a1_in1k`). **No artifact or
  exposure features** go into the detector. External OOF logits plug in via `align_by_id` (errors on missing/duplicate ids) + `softmax`.
- Group-aware OOF: near-duplicate groups (team border-ring rule, union-find from `data.cleaning`); `StratifiedGroupKFold`.
- Scores: self-confidence, margin, confident-learning per-class thresholds (off-diagonal confident joint + suggested label), multi-model
  disagreement (fraction of models rejecting the label, std of p(label)).
- Synthetic noise: `flip_labels` random or class-dependent (morphologically adjacent classes, `ADJACENT`), stratified per class.
- Leakage control: `nested_cleaning_eval` decides removals from an inner OOF on the outer training fold only (unit test: scrambling the
  outer-validation rows' training labels leaves that fold's result unchanged). `structured_benchmark` scores each overexposed copy with
  models whose training folds exclude its matched original, and compares raw vs corrected label on the same image (exposure held constant).

**Provisional results** (pool 3,004, provisional 5-fold group-aware folds, linear probes):

| | Result |
|---|---|
| Probe WF1 (OOF) | LR ConvNeXt-T 0.580, LR ResNet-50 0.503, kNN ConvNeXt-T 0.437 |
| Random flips, AUROC (self-confidence) | 0.910 / 0.912 / 0.878 at 5 / 10 / 20 % |
| Class-dependent flips, AUROC (margin) | 0.805 / 0.779 / 0.716 |
| Overexposed benchmark, same-image AUROC | 0.704 (LR ConvNeXt-T); exposure-confounded mixed AUROC 0.818 |
| Nested cleaning, +10 % random flips | CL rule +0.048 WF1 (15/15 folds), lowest-5 % rule +0.025 (14/15) |
| Nested cleaning, given labels | CL −0.002, lowest-5 % −0.010 → no evidence of removable real noise with these probes |

Interpretation: detection quality is bounded by the probe (WF1 0.58 vs ≈ 0.85 for the team's fine-tuned models), which is why the
confident-learning rule flags ~26 % of the pool, mostly probe errors. The research targets (AUROC ≥ 0.90) are met only for random flips.
Conflicting duplicate pairs: OOF favours `00713` (2) over `00854` (0) and `01821` (9) over `00284` (7); `00944`/`02152` is unresolved (both suggested 7).

**Decision (2026-11-30):** the negative real-label cleaning results above are kept as reported. Further real-label cleaning
experiments are **paused** until stronger fine-tuned OOF predictions are available from the team.

## B. Structural features — `data/morphology.py`, `tests/test_morphology.py`, `notebooks/4-Morphology.ipynb`
Pipeline: luminance grey → (blur) → 16-px border sky-median subtraction → (normalisation) → segmentation (smoothed > 2σ, component nearest
the pixel-grid centre) → 35 rotation/reflection-invariant features about the flux centroid. Output: `artifacts/morphology/features.csv`
(19,064 rows, all finite). Noise corrections use white-noise expectations (no fitted constants).

Verification:
- Synthetic: exact invariance (rtol 1e-6) under 90/180° rotations, flips and transposes; ≤ 3 % abs / 5 % rel change under 17–73°
  interpolated rotations; ellipticity of q = 0.5 within 0.05; exponential-disk concentration 2.7 (textbook); de Vaucouleurs more
  concentrated, higher Gini, lower M20; noise-corrected asymmetry ≈ 0 for symmetric noisy galaxies; bar raises m = 2 power and lowers
  radial gradient alignment; exact intensity-scale invariance; finite outputs on blank, zero and pure-noise frames for all normalisations.
- Real images (150): exact transforms change nothing; 45° rotation changes outer-band Fourier/asymmetry by ≤ ~16 % (median).

Findings (clean train, descriptive):
- Class medians are physically consistent (Round e = 0.09, Cigar 0.56, edge-on 0.69–0.78; Merging highest asymmetry and M20; edge-on
  most concentrated; loose/barred spirals highest spiral term). Top mutual information: m = 2/m = 4 inner Fourier, elongation, ellipticity,
  radial gradient alignment, smoothness.
- Preprocessing: background subtraction is essential (mean ρ 0.07 without); mean-RGB ≈ luminance (0.97); single channels differ (0.83);
  peak normalisation is exactly invariant; asinh (0.82) and blur (σ = 1: 0.79, σ = 2: 0.65) mostly move asymmetry/smoothness.
- Exposure (996 copy/original pairs): shape and size features robust (ρ ≥ 0.98); Gini 0.67, M20 0.59, mid-profile ratios 0.45 are
  exposure-sensitive.
- Train vs test (KS, descriptive): largest shifts in Gini 0.17, centroid offset 0.14, asymmetry 0.09, smoothness 0.09 (consistent with
  test blur); shape features ≤ 0.02.

## Not done (by design)
No official-fold CV, no classifier trained on structural features, no fusion, no neural training, no test-based fitting.
