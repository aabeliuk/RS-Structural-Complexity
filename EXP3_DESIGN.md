# Experiment 3, pre-specified design (2026-12-08)

## Question
When collaborative structure is removed from a dataset while every simple
descriptor is held fixed, do normalised RMSE_SC and d_spec respond, and
does the gain of recommenders over most-popular fall with them?

## Data
The 20 main-study datasets, seed-0 instance. Validation and test files
and the item catalog are unchanged. Only the training file is modified.

## Manipulation: degree-preserving rewiring
For a level q, repeatedly pick two training interactions (u1,i1),(u2,i2)
at random and replace them with (u1,i2),(u2,i1), provided neither new
pair already exists in that user's train, validation or test data.
Continue until a fraction q of the training interactions has been swapped
at least once. For q = 1, perform 10 x (number of interactions) accepted
swaps. Levels: q in {0, 0.1, 0.25, 0.5, 0.75, 1}. Seed fixed.
Invariants, asserted for every rewired file: each user's and each item's
number of training interactions is unchanged; no duplicate pairs; hence
sparsity, n_users, n_items, interactions per user, popularity Gini and
entropy, and the most-popular reference are identical to q = 0.
Report the share of original interactions retained at each q.

## Measurements at each q
- Predictors on the rewired binary training matrix, as in the main study
  (p = 0.1, alpha = 0, k = 50 capped, 5 iterations): normalised RMSE_SC,
  d_spec, SVD RMSE, raw RMSE_SC, effective rank, d_spec_rel, d_spec_norm.
- Target: log(best NDCG@10 / most-popular NDCG@10) on the unchanged test
  set, with EASE (reg_weight fixed per dataset to the value selected in
  the main study). LightGCN at q in {0, 0.5, 1} as a secondary check.
  q = 0 reuses the main-study results.

## Primary tests (Holm over the three)
- H7: normalised RMSE_SC responds to q. Per dataset, Spearman between q
  and the predictor over the 6 levels; mean over datasets with bootstrap
  95% CI over datasets. Supported if the CI excludes zero. Predicted
  sign: positive.
- H8: the same for d_spec. Predicted sign: negative.
- H9: within datasets, normalised RMSE_SC tracks the target. Per dataset,
  Spearman between predictor and target over the 6 levels; mean over
  datasets with bootstrap CI. Supported if the CI lies below zero.
By construction, Gini, entropy, sparsity and the size descriptors are
constant within a dataset and cannot track the target.

## Secondary (exploratory)
- The same tests for SVD RMSE, raw RMSE_SC, effective rank, d_spec_rel
  and d_spec_norm, and the paired difference between normalised RMSE_SC
  and SVD RMSE in how closely each tracks the target.
- Sensitivity: the smallest q at which each predictor differs from its
  q = 0 value by more than 3 times its between-iteration SD.
- Other metrics and cutoffs; LightGCN.

## Notes
- Declared after the Experiment 1 results on 20 and 27 datasets and the
  Experiment 2 Part A detection results were seen.
- This separates the metrics from popularity and size descriptors. It is
  not expected to separate them from a plain SVD error; that comparison
  is reported whichever way it goes.

## Decision (2026-12-09, after the pilot, before any model fit)
H9 target reference: the most-popular reference is recomputed for each rewired training file (the
main-study definition applied at each q): target(q) = log(best NDCG@10(q) / most-popular NDCG@10(q)).
Sensitivity analysis: the same with the q = 0 reference, log(best NDCG@10(q) / most-popular NDCG@10(0)).
See EXP3_DEVIATIONS.md (2026-12-09 10:40) for why the reference is not invariant.
