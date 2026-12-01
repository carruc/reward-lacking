# Competitive roadmap — independent morphology-aware, corruption-robust classifier

Goal: maximise test weighted F1 with an independently trained model. Reference points (teammates' pipeline, for context only):
public LB 0.8584, CV 0.8659. Ambition: 0.88–0.90 (not guaranteed). Primary metric: weighted F1 on our frozen folds; the public
leaderboard is never used to choose hyperparameters.

## Compliance record
- Task data: competition images and labels only. Folds: `splits/folds_v1.csv` (+ manifest with SHA-256 of the split file,
  `train.csv` and the alien annotations). Original dataset files are untouched.
- Pretrained weights: general-purpose timm checkpoints only; exact `hf_hub_id`, tag and licence are written to every run's
  `metrics.json` (`provenance`). DINOv2 (LVD-142M, curated web images) and CLIP-LAION ConvNeXt are general-purpose image corpora,
  not astronomy-specific. **Flag:** ConvNeXt V2 weights are CC-BY-NC-4.0 (non-commercial; acceptable for academic use).
- **Flag — inferred label corrections:** training on the 996 overexposed copies with their matched original's label is an
  inferred label correction. It is implemented (`include_overexposed_corrected`) but **off by default** and must not be enabled
  without organizer permission. Original labels are never modified.
- **Flag — augmentation ranges:** all ranges are generic, pre-specified magnitudes (`model/augment.py`); none is calibrated to test
  statistics. Stripe and colour-patch augmentations are motivated by artifact types present in the training set.
- **Flag — test-time augmentation:** 8-view dihedral averaging with frozen weights is fixed-model inference (no parameter update,
  no adaptation). We consider it compliant; drop it if the organizers disagree.
- No pseudo-labelling, self-training, transductive learning, test-time adaptation, external data, or other teams' code.
- Unconfirmed alien candidates (5): kept in their own role, excluded from training and from the headline metric by default,
  reported separately by every run.

## Multi-fidelity plan
| Stage | What | Where | Budget (measured MPS → cloud TBD) | Decision rule (fixed in advance) |
|---|---|---|---|---|
| S0 | Smoke + 1 real epoch (done) | MPS | minutes | pipeline correct, throughput measured |
| S1a | A01 vs A02 ConvNeXt-T, fold 0, 20 ep | MPS | ≈ 0.4 h each | baseline; morphology kept only if Δ ≥ +0.005 on folds 0–1 |
| S1b | Backbone screen, fold 0, 15 ep, abort if best < 0.70 at ep 5 or < 0.80 at ep 10 | MPS overnight (base sizes); cloud (large ViTs) | 0.55–1.3 h each (base), ≈ 3.9 h (DINOv2-L) on MPS | keep top 3 by fold-0 WF1 (ties within 0.01 → prefer cheaper / more diverse) |
| S2 | Recipe ablations on the best backbone, folds 0–1: geom vs robust aug, class-weighted CE, 384 px, morphology fusion | cloud | 2 × per-fold cost each | adopt a change only if mean Δ ≥ +0.005 on folds 0–1 |
| S3 | 5 folds for 3–4 diverse finalists | cloud | 5 × per-fold cost | — |
| S4 | Nested greedy OOF ensemble → submission | local | minutes | report nested OOF WF1; final weights on all OOF |

Single-fold differences below ~0.01 are within noise (600 validation images); decisions near the threshold use two folds.

## Backbone priority (S1b order)

Local overnight queue `queues/s1b_local_mps.json`: items 1–4 (b02, b01, b06, b05, b03, b07, b04), one at a time, run with
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.9` so an out-of-memory model fails cleanly instead of
swapping (the low ratio must be set too: its default 1.4 exceeds 1.0 and MPS refuses to start). Item 5 (b08, b09) is reserved
(DINOv2-L already peaks at 15.2 GB at 252 px, batch 16; 336 px leaves no headroom on 24 GB and runs ≈ 4–5 h/fold) for a cloud GPU (`queues/s1b_cloud_screen.json --only ...`),
only with approval. S1a runs folds 0–1 because the morphology decision rule needs both.

1. ConvNeXt-L CLIP-LAION (`b02`): strongest single family in the team's earlier work; 1.3–1.7 h/fold on MPS.
2. ConvNeXt-B IN-22k (`b01`): strong, cheaper (0.7–0.9 h/fold).
3. EVA-02-B @336 (`b06`), DINOv2-B @252 (`b05`): different pretraining (MIM / self-distillation) for ensemble diversity.
4. ConvNeXt V2-B (`b03`), EfficientNetV2-M @384 (`b04`), SwinV2-B (`b07`).
5. DINOv2-L @336 (`b08`), EVA-02-L @336 (`b09`): expensive (≈ 4–5 h/fold on MPS-equivalent); only if a base-size ViT is competitive.

## Measured compute (Apple M4 Pro, MPS, bf16; training img/s at the listed batch)
ConvNeXt-T 37.8 · EffNetV2-S 36.5 · ConvNeXt V2-T 27.7 · ConvNeXt-S 22.7 · DINOv2-B/252 20.3 · EVA-02-B/252 16.7 · ConvNeXt-B 15.4 ·
ConvNeXt V2-B 11.5 · SwinV2-B 11.2 (no channels_last) · ConvNeXt-L 8.4 · DINOv2-L/252 5.0. Peak memory 3.5–15.2 GB.
One real ConvNeXt-T epoch on fold 0 (2,399 train / 599 val images) + 8-view TTA: 1.62 min. Per-config fold estimates:
`notebooks/7-TrainingReadiness.ipynb` §6. The six benchmarked base-size S1b configs sum to ≈ 6.6 h on MPS (15 epochs, upper
bound): feasible locally overnight. EfficientNetV2-M @384 and EVA-02-L were not benchmarked. Cloud is needed for the large ViTs
(DINOv2-L ≈ 3.9 h/fold on MPS) and for 5-fold finalists (e.g. ConvNeXt-L ≈ 8.5 h for 5 folds on MPS).

## Morphology in the final model
Phase 03 showed structural features help *frozen* probes; whether they help a fine-tuned network is the S1a/S2 question. If A02
does not beat A01 by the fixed rule, it is dropped from the competitive model and kept only as a research result.

## S1a result (2026-12-01): A01 RGB vs A02 RGB + morphology, ConvNeXt-T, folds 0–1, 20 epochs, seed 42

| | A01 | A02 | Δ (A02 − A01), fold 0 / fold 1 |
|---|---|---|---|
| Val WF1 (8-view TTA, headline) | 0.8370 | 0.8429 | **+0.0058** (+0.0072 / +0.0045) |
| Val WF1, single view | 0.8383 | 0.8299 | −0.0084 (−0.0073 / −0.0095) |
| Macro F1 (TTA) | 0.8300 | 0.8352 | +0.0052 |
| Synthetic-corruption WF1, mean of 5 | 0.8185 | 0.8181 | −0.0004 (exposure/noise +0.008, stripe −0.007, patch −0.012) |
| Audit-flagged real corrupted images (n = 24) | 0.578 | 0.604 | +0.027 (too few to interpret) |

Paired bootstrap on the 1,199 pooled OOF images: Δ = +0.0057, 95 % CI [−0.0040, +0.0158], P(Δ ≤ 0) = 0.13. The two models
disagree on 47 images (A02 alone right on 21, A01 alone right on 15). Largest per-class gain: class 7 (+0.014, both folds).
Learned fusion weight α ≈ 0.17–0.18 (init 0.1), so the network does use the morphology branch. Both runs: 25–27 min/fold,
4.6 GB peak, no overfitting (validation loss still falling); best epoch 17–20 of 20, so the schedule is at most slightly short.

**Decision.** A02 passes the pre-registered rule (mean Δ ≥ +0.005 on folds 0–1, both folds positive), so the morphology branch
stays in the candidate set. The evidence is weak: the margin is inside single-model noise, the gain exists only with TTA (it
reverses without TTA), and robustness to stripe/patch corruptions is slightly worse. It therefore does **not** become a default
for every backbone: S1b screens RGB-only backbones, and morphology is re-tested once on the best S1b backbone in S2 under the same
rule. It is dropped from the competitive model if that test fails. Open question for S2: why TTA helps A02 (+0.013) but not A01
(−0.001). A02's predictions appear less invariant to D4 transforms, even though its morphology input is exactly D4-invariant.
