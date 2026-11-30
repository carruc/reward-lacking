# Phase 01 — Dataset Audit & Automated Corruption Detection

Branch `alexandra/morphology-aware` (merge of `origin/diagnostics@aa9cbec`). Code: `data/audit.py`, `data/artifacts.py`,
`model/device.py`, `tests/test_artifacts.py`. Executed notebook: `notebooks/2-ArtifactAudit.ipynb`.
Run: `uv run detect-artifacts [--force]` → `artifacts/audit/` (git-ignored): `artifact_flags.csv`, `features.csv`,
`overexposed_matches.csv`, `near_duplicates.csv`, `alien_candidates.csv`, `prevalence.csv`, `summary.json`, `figures/`.
Array caches (`block_chroma.npz`, `ring.npz`, `embed_*.npz`) store their row image ids and are refused on mismatch.

## Inputs
- `artifacts/dataset/` (unmodified; `train.csv` sha256 `e83f0024…`).
- Alien annotations (Pietro, 26 Nov): `artifacts/annotations/train_extra_labels_2026-11-26.csv`, sha256 `9f670e4a…`.
  Same 4,328 ids and labels as `train.csv`, plus `extra_labels` (327 × `alien`).
- One general-purpose ImageNet-1k model, `convnext_tiny.fb_in1k`, used only for frozen embeddings.

## Method and thresholds (all fitted on train only; none chosen to match a known count)
| Corruption | Score | Flag rule | Evidence tier |
|---|---|---|---|
| Blank | grey std | < 5 (reused from `data.cleaning`) | verified (constant frame) |
| Overexposure | median RGB of 16-px sky border | > Otsu threshold of train sky histogram = **51.3** | suspected |
| Overexposed duplicate | best border-ring match (team vector) to a normal-exposure train image | > 99.999th pct of non-best pairings = **0.81** | verified |
| Alien | 1-NN margin in embedding space, exemplars = 30 % dev split (hash of id) | margin > 0 (no tuned threshold) | verified only if annotated |
| Banding | max over rows/cols of half-line median of the line minus its ±3 neighbours, in noise σ | robust z vs clean train > 8 | suspected |
| Colour cast | chroma norm of sky median | robust z vs clean train > 8 | suspected |
| Local colour | area of 8×8 block medians with \|R−G\| > train block P99.9 (= 85.5) | ≥ 1 % of frame | suspected |
| Blur | MAD(sky Laplacian)/MAD(sky pixels); white noise = √20 ≈ 4.47 | < clean-train P1 = **2.07** | suspected (continuous) |

"Clean train" reference = train images with sky ≤ Otsu and not blank (n = 3,330).

## Findings
- **Integrity**: 19,064 PNGs, all RGB 256×256; no missing labels; **0 exact duplicates** (within or across splits).
- **Overexposed copies**: 997 train images above the Otsu threshold; **996 verified** duplicates. The set and every matched original are
  identical to the team's `dropped_samples.csv`, reached independently. Deterministic label corruption:
  2→3 (259), 3→2 (301), 5→6 (203), 6→5 (232), 3→0 (1). The unverified one (`train_02383`) sits exactly on the threshold (51.33).
  Test: 362 suspected overexposed (2.5 % vs 23 % in train).
- **Aliens (reported metric)**: held-out eval split (n = 3,014) against the **raw manual annotations**: recall **1.000** (223/223),
  precision **0.982** (4 FP), F1 0.991. **0 aliens detected in test** (max test margin −0.20).
- **Alien candidates (separate, unconfirmed)**: 5 detector positives without an annotation (`train_02751, 02936, 02948, 03536, 04234`;
  4 eval, 1 dev) were visually inspected and appear to carry the alien overlay. They are listed in `alien_candidates.csv`
  pending independent teammate confirmation, are **not** counted as positives in any metric, and are still inside the team's
  `clean_folds.csv` (which is not modified here). If confirmed, the total would be 332, consistent with the team's 332-image HDBSCAN cluster.
- **Near-duplicates** (after removing aliens/overexposed/blank, border-ring > 0.90): 4 pairs, **3 with conflicting labels**
  (`00284`/`01821` 7 vs 9, `00713`/`00854` 2 vs 0, `00944`/`02152` 2 vs 6), which is confirmed label noise.
- **Test-only artifacts**: large colour washes and blotches, hue-rotated galaxies (cyan/green/magenta), and saturated coloured stripes.
  Local colour flags: test 1.48 % vs train 0.67 %; banding 0.42 % vs 0.35 %. Test is softer (median sharpness 2.76 vs 3.21);
  9.3 % of test images are below the train P1 sharpness. 12.8 % of test images carry ≥ 1 suspected corruption.
- **Class structure**: overexposed duplicates occur only in raw classes 2, 3, 5, 6; aliens are spread across all classes
  (24–39 each, 33 % of class 4).

## Limitations
- Only aliens have ground truth. Banding, colour and blur are suspected. Their rules are robust-z / quantile thresholds on clean
  train, so the train prevalence is partly set by the rule.
- Banding misses stripes shorter than half a line. Borderline flags (z 8–12) include alien-template edges and axis-aligned
  edge-on galaxies. The threshold was fixed before inspection and not re-tuned.
- Local colour can fire on genuinely green/cyan saturated stars in train. Whether these are corruptions is undetermined.
- Blur is a continuous train→test shift; use the score, not the flag. The metric needs visible sky.
  Controlled Gaussian blur on 200 clean train images: the score decreases strictly for **100 %** of images over σ = 0–1.5 px
  (median 3.12 → 2.43 → 0.97 → 0.54), then plateaus at ≈ 0.4–0.5 for σ ≥ 2 (uint8 quantisation noise floor). It detects
  blur up to ~1.5 px but cannot rank stronger blur. The flag fires on 25 % of images at σ = 0.5 and 100 % at σ ≥ 1.
- Test overexposure has no cross-image verification (no train match exists for test images).
- Alien detection depends on one ImageNet backbone; exemplars come only from dev annotations.

## Verification
- Cache alignment: 30 random images recomputed from raw PNGs and compared by id with the cached rows. Max abs difference 0
  for scalar features, chroma and ring vectors; embedding cosine ≥ 0.99999.
- Unit tests: `tests/test_artifacts.py` (synthetic stripes, blur, colour patches, overexposure matching, 1-NN LOO, id-aligned caches).

## Not done (by design)
No folds were created or modified; nothing was trained; no test image influenced any threshold.
