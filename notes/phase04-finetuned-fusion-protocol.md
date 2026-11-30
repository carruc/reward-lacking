# Phase 04 protocol — fine-tuned morphology fusion (pre-registered; NOT yet run)

Status: **superseded (2026-11-30)** — the team now trains independently, so team folds/logits will not be used. The protocol and
implementation are kept as a research record; nothing in this file was ever run on real data.

Original status: **blocked on team artifacts.** Implementation: `model/stacking.py`; synthetic tests: `tests/test_stacking.py`.
No official result may be reported until every input below is present and passes `validate_provenance`.

## Required inputs from the team
1. Official `clean_folds.csv` and its SHA-256 (all alignment is by image id; positional team arrays are accepted only together with the
   exact `clean_folds.csv` they were written against, verified by hash).
2. **Nested base-model predictions** (logits or penultimate embeddings) in the long format below, for each base model to be stacked:
   - *outer-evaluation blocks* `(outer=k, inner=-1)`: predictions for fold-`k` images from the existing fold-`k` model (trained on all
     folds ≠ k) — these are the ordinary OOF predictions the team already has;
   - *inner blocks* `(outer=k, inner=j)`, j ≠ k: predictions for fold-`j` images from a model trained on the three folds ∉ {k, j}.
     This needs 4 extra fine-tunes per outer fold (20 per backbone). Without them, the meta-classifier's training features for outer
     fold k come from base models that saw fold k's labels, so outer-fold evaluation is **not** leakage-free.
3. A manifest: one row per block with `model, outer, inner, train_folds` (e.g. `"0,2,3"`), and optionally `checkpoint_sha256`, `source`.
4. The existing ensemble's OOF probabilities (by id) and how its weights were fitted (on all OOF vs nested).
5. For M06: per-block penultimate embeddings in the same nested format (checkpoints per block, or exported features).
6. Optional: the same blocks for the 996 overexposed copies (fold = matched original's fold), for corruption-specific evaluation.

Long format: columns `model, outer, inner, id, f_0 … f_{d-1}`.

## Experiments (meta-classifiers fitted only on each outer fold's meta-training rows)
| ID | Meta-features | Meta-classifier |
|---|---|---|
| M05a | team logits only | StandardScaler → multinomial LR (C by inner group-aware CV) — matched baseline |
| M05b | logits + 35 structural features | same |
| M05c | logits + one structural family (geometry, radial, CAS, Gini/M20, gradient, Fourier) | same |
| M05d | confidence gate: M05a prediction if its max-probability ≥ τ, else M05b; τ chosen on inner OOF of the meta-training rows | — |
| M06 | fine-tuned penultimate embeddings (PCA 256 in fold) with / without structural features | LR |

Comparisons: each of M05b–d against **M05a** (matched logits-only meta-classifier) and against **the existing ensemble** as delivered.
The existing ensemble's weights were fitted on all OOF rows, so it is an optimistic baseline unless nested weights are supplied.

## Evaluation
Clean WF1 (primary), macro F1, per-class F1, confusion matrices; corruption-specific WF1 on overexposed copies (if supplied) and on
validation images flagged by `data.artifacts` (suspected blur, colour, banding). Paired per-fold differences; **group-aware** paired
bootstrap (resampling near-duplicate groups, 2,000 draws).

## Research targets (fixed in advance; not acceptance gates)
For each of M05b, M05c (best family pre-specified as Fourier, from Phase 03), M05d vs M05a: mean per-fold ΔWF1 ≥ +0.005, Δ > 0 in ≥ 4/5
folds, group-bootstrap 95 % CI lower bound > 0. Negative results are reported as such.

## Known limitation of strict nesting
Inner base models train on 3 folds (60 %), outer-evaluation models on 4 (80 %); the meta-classifier is therefore trained on features
from slightly weaker models than it is evaluated on. This biases the fusion estimate conservatively; it is accepted.
