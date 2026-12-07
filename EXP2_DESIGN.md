# Experiment 2, pre-specified design (2026-12-07)

## Question
Do interaction-level structural-complexity (SC) scores identify noisy
interactions, and do they select training data better than random, on a
test bed where models clearly beat most-popular? Do they add anything
over a plain SVD residual?

## Data
The 20 main-study datasets, seed-0 instance (the single instance for the
three datasets used in full). The existing train/validation/test files
are used unchanged. Every manipulation touches the training file only.
Validation, test and the item catalog are fixed for every condition.

## Scores (computed on the training matrix given, binary, no labels)
All scores are oriented so that HIGHER = more likely noise / harder.
- SC: the per-interaction perturbation error of the paper's method as
  implemented in the corrected compute_difficult_ratings (binary, alpha =
  0, p = 0.1, k = 50 capped, 10 partitions so every interaction is
  perturbed once, state reset per partition), averaged over 3 seeded
  repetitions.
- SVD-heldout: same partitions and same SVD of the perturbed matrix, but
  the removed entries are reconstructed with the uncorrected singular
  values (no spectral correction). Averaged over the same 3 repetitions.
- SVD-insample: squared residual of the rank-k SVD of the full training
  matrix.
- Item similarity (the "Sim" rule), item popularity (low = noise),
  BPR-MF loss, pointwise cross-entropy MF loss (T-CE style), all as in
  selection_baselines.py.
- Random.

## Part A: noise detection (primary)
Noise injection. For each user, replace a fraction r of training
interactions, chosen uniformly, with items the user has not interacted
with in train, validation or test, drawn with probability proportional to
item popularity in the training data. Each user keeps the same number of
training interactions. r = 0.2 (primary), 0.1 and 0.3 (secondary).
Seed fixed. Record the injected set as labels; no score sees the labels.

Detection metric. AUC of each score for separating injected from genuine
interactions, per dataset. Also precision among the top r fraction.

Primary tests, across the 20 datasets at r = 0.2, Holm over the two:
- H3: the SC score detects noise. Mean AUC with bootstrap 95% CI over
  datasets; supported if the CI lies above 0.5.
- H4: SC beats SVD-heldout. Paired difference in AUC per dataset; mean
  difference with bootstrap 95% CI over datasets; supported if the CI
  lies above 0.

Secondary: SC against every other score (paired differences with CI);
r = 0.1 and 0.3; uniform instead of popularity-proportional noise;
per-dataset table of all AUCs.

Denoising utility (pre-specified secondary). At r = 0.2, remove the 20%
highest-scored training interactions per user (each user keeps at least 2)
and train on the rest. Conditions: clean (original training data), noisy,
and noisy with removal by SC, SVD-heldout, item similarity, cross-entropy
loss, and random (3 seeds). Evaluate on the fixed clean test set.
Report NDCG@10 and Recall@10 at 10 and 20 relative to the noisy
condition, and the share of injected interactions each rule removed.
- H5: removal by SC gives higher NDCG@10 than random removal (paired over
  datasets, random averaged over its 3 seeds, bootstrap CI above 0).

## Part B: selection on clean data (secondary experiment)
Keep 50%, 70% or 90% of each user's training interactions (rounded, at
least 2 per user). Rules: SC-Low (keep lowest SC), SC-High, SVD-heldout
low, item similarity (keep most similar), popularity head, low
cross-entropy loss, Temporal (most recent), Random (3 seeds).
Metric: RPA = (NDCG@10 subset - NDCG@10 full) / NDCG@10 full, on test.
- H6: SC-Low beats Random at 50% (paired over datasets, Random averaged
  over 3 seeds, bootstrap 95% CI of the mean difference above 0).
- Reported alongside: SC-Low against SVD-heldout and against each other
  rule; the standard deviation across Random seeds as the noise floor;
  all rates.

## Models and training
- EASE on every condition, with reg_weight fixed per dataset to the value
  selected in the main study on the full data.
- LightGCN (same settings as the main study) on a reduced set: Part A
  utility conditions clean, noisy, SC removal, SVD-heldout removal and
  one random removal; Part B at 50% for SC-Low, SVD-heldout, item
  similarity and one Random seed.
- Full ranking, same metrics stored at 10 and 20 as in the main study.
- The clean full-data results of the main study are reused.

## Notes
- No claim that a subset beats full-data training is being tested.
- The comparison SC vs SVD-heldout isolates the contribution of the
  spectral correction; its result is reported whichever way it goes.
- 20 datasets: mean differences smaller than the between-dataset spread
  may not be detectable.

## Implementation note (2026-12-07, before any Experiment 2 result was computed; not a deviation)
SC and SVD-heldout are computed by exp2_scores.py, which runs the same per-partition procedure and
library functions as compute_difficult_ratings (convert_to_sparse_matrix, sample_zero_forever,
compute_perturbation_impact; binary, alpha = 0, 10 partitions, state reset per partition, k = 50
capped at min(n, m) / 4) on the fixed training files. compute_difficult_ratings itself cannot be
used on them because it performs its own hold-out split from the raw dataset.
One-time equivalence check (exp2_sc_equivalence.py): on ml-1m (seed-0 training matrix, 322,158
interactions), both implementations run on the same matrix with np.random seeded 0, 1, 2 (one
repetition each). Maximum absolute difference in SC over all interactions and seeds: 3.4e-06
(mean 2.7e-08; Spearman between the two 0.9999999999997); the difference is float32 rounding in the
prediction step, partitions and relocations being identical.
