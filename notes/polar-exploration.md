# Polar-coordinate representations — exploratory results

Code `data/polar.py`, tests `tests/test_polar.py` (20), executed notebook `notebooks/6-PolarRepresentations.ipynb`.
Training images only (2,998 clean train images; 996 overexposed copy/original pairs); nothing trained or fitted. Class comparisons are
single-feature descriptive statistics, not cross-validated classifiers.

## Method
Luminance, sky-subtracted image (as `data.morphology`) → polar grid around the flux centroid (64 radii × 128 angles, r from max(1, 0.1 r80)
to 1.5 r80, linear or logarithmic in r) → F_m(r) along θ. Features (20 per representation):
- angular power |F_m|²/max(F_0, N_θσ)² for m = 1..4 in 3 bands (0.2–0.5, 0.5–1.0, 1.0–1.5 r80);
- spiral phase fit for m = 2, 3: weighted regression of unwrapped arg F_m on ln r over 0.2–1.2 r80 → |slope|, R², pitch
  ψ = atan(m/|slope|), mean mode amplitude. Too few radii above the noise floor → "no winding" (slope 0, R² 0, ψ = 90°).

## Synthetic verification (tests)
- Logarithmic 2-armed spirals: pitch 12°, 20°, 35° recovered within 3° (R² > 0.9); 12° < 30° ordering preserved.
- Bar: phase constant (ψ > 70°), inner m = 2 power > 10× the unbarred disk.
- Exact invariance (rtol 1e-6) under 90° rotation, reflection and transpose; 23–71° interpolated rotations change pitch < 2° and
  m = 2 power < 10 %; Gaussian blur σ = 1, 2 changes pitch < 3°; finite outputs on blank, zero and noise frames.
- **Negative:** the hypothesis that log-polar sampling beats linear-polar for tight spirals was not supported synthetically — both
  recover a 10° pitch (64 radial samples are fine enough over the fitted range).

## Real images
- **Spiral pitch does not transfer.** Median m = 2 pitch: Barred 69°, Tight 76°, Loose 71° — tight spirals are *not* more tightly wound
  than loose ones by this measure, and phase-fit R² is low (0.15–0.6). Single-feature AUROC of the pitch: barred vs tight 0.57, tight vs loose
  0.55, barred vs loose 0.52 (log-polar) — near chance. At 256 px with blur, the m = 2 phase is dominated by bulge/bar ellipticity rather
  than arms; arms are rarely resolved well enough for a clean phase–ln r relation.
- **Angular power carries the signal.** Best single features: inner-band m = 4 power — barred vs tight AUROC 0.80, tight vs loose 0.75;
  m = 3 power (mid band) barred vs loose 0.69. Kruskal–Wallis across 5/6/7 is largest for inner m = 4, m = 2, m = 3 power.
- **Log vs linear:** log-polar is consistently a little better for the phase features (Kruskal H for pitch 8.7 vs 4.0; R² 31.7 vs 19.3)
  and for power; neither makes the pitch useful.
- **Phase coherence (R²)** is highest for Barred (0.61) and Loose (0.51), consistent with a bar's constant phase and with resolved arms,
  but weakly separating (AUROC ≤ 0.63).

## Robustness (Spearman ρ vs original, mean / min over 20 features)
| | rot90 (exact) | rot45 (interpolated) | blur σ=1 | blur σ=2 | exposure copy vs original |
|---|---|---|---|---|---|
| log-polar | 1.000 / 1.000 (max abs diff 3.6e-12) | 0.922 / 0.724 | 0.720 / 0.372 | 0.551 / 0.256 | 0.795 / 0.501 |
| linear-polar | 1.000 / 0.999 (max abs diff 2.6e-2) | 0.927 / 0.727 | 0.722 / 0.402 | 0.564 / 0.319 | — |

Linear-polar is not bit-exact under 90° rotation: radii near the amplitude threshold can enter or leave the phase fit under float
differences; predictions-level impact is negligible (ρ ≥ 0.999). Polar features are markedly more blur-sensitive than the shape features of
`data.morphology` — a real concern given the softer test set.

## Limitations
Single centroid (no bar/bulge decomposition), fixed fit range and noise floor chosen a priori, m ≤ 4, chirality discarded by design
(|slope|), luminance only, no deprojection of inclined discs (inclination distorts both pitch and m = 2 power).

## Recommendation
Do not pursue the phase-based pitch further at this resolution. Keep the log-polar angular-power features as a candidate structural
family (they overlap the existing `fourier_*` features in `data.morphology`, so test them as a replacement/addition inside the Phase 03/04
fusion protocol rather than as a new model). A deprojection step (using the second-moment axis ratio) is the cheapest change that could
make pitch meaningful and is the only polar follow-up worth a synthetic test.
