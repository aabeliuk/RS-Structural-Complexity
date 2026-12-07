# Experiment 1, pre-specified design (2026-12-04)

## Question
Do normalised RMSE_SC and d_spec, computed on the training matrix without
training a model, predict how much recommenders gain over a most-popular
ranking?

## Data
- All 27 Experiment 1 datasets, from the raw files.
- Drop duplicate user-item pairs, keeping the latest.
- 5-core filter on the raw data (users and items with at least 5
  interactions, iterated until stable).
- Sampling: add users in seeded random order, each with the complete
  history, until the sample AFTER a second 5-core pass reaches 400,000
  interactions. Use the smallest number of users that reaches the budget.
  If the dataset is exhausted first, use it in full after the 5-core
  filter.
- 3 seeds per dataset; 1 if the dataset is used in full.
- Exclusion: a dataset is excluded if, after filtering, it has fewer than
  500 items or fewer than 20,000 interactions. List every exclusion with
  its sizes.

## Split and evaluation
- Per user, order by timestamp and split 80/10/10 into train, validation
  and test, with at least 1 validation and 1 test interaction per user.
  Timestamp ties broken by a seeded shuffle; seeded random order where
  there are no timestamps. Files written once per instance and used by
  every model.
- Guards: no validation or test row in training; same users and item
  catalog for every model on an instance; ids read as text.
- Full ranking over the instance's catalog, excluding each user's training
  and validation items. Evaluation batches capped at 2 million user-item
  pairs; batched against one-user evaluation accepted within 1e-3, with
  the maximum deviation recorded per run.

## Models
- Attempt all 22 models of the paper's Table 3: ItemKNN; BPR, FISM, DMF,
  ENMF; NeuMF, NNCF, ConvNCF, CDAE, EASE; GCMC, SpectralCF, NGCF, DGCF,
  LightGCN, SGL, SimpleX; MultiDAE, MultiVAE, MacridVAE, RecVAE;
  NCE-PLRec. Plus the exact most-popular reference and the analytic random
  reference.
- RecBole default hyperparameters, one configuration per model, fixed
  training seed. EASE reg_weight from {50, 250, 1000} on validation.
- Up to 100 epochs, evaluation every epoch, early stopping on validation
  NDCG@10 with patience 10. Epochs counted from validation passes.
- Timing run first: all 22 models on 3 instances (smallest, median and
  largest catalog). A model is dropped before the full run if it fails on
  any of the three or takes more than 45 minutes on one instance.
- During the full run, a model that fails on any instance is reported per
  model and excluded from best-of.
- Best-of-models: the model with the highest validation NDCG@10 among the
  models that complete on every instance. Its test values are used for
  every metric.
- Requirement: best-of must contain at least one model from each of the
  six families of Table 3. If a family has none, stop and report.

## Metrics stored
For every model and instance: P, Recall, NDCG and MRR at cutoffs 10 and
20, on validation and test; the same for most-popular and random; best
epoch, epochs run, wall time.

## Predictors
On the binary training matrix (80% split), p = 0.1, alpha = 0, k = 50
(capped at min(n, m) / 4), 5 perturbation iterations with fixed seeds:
- normalised RMSE_SC = RMSE_SC / SVD RMSE;
- d_spec.
Also stored, secondary: raw RMSE_SC, SVD RMSE, and the ratings variant
(true ratings, alpha = 0.7) where ratings exist.
Baselines: sparsity, effective rank, SVD RMSE, mean interactions per user,
popularity Gini, popularity entropy normalised by log(n_items), n_items,
n_users.

## Primary target
log(best NDCG@10 / most-popular NDCG@10) on test, averaged over a
dataset's seeds. One point per dataset.

## Primary tests (two, Holm-corrected)
Spearman across datasets, bootstrap 95% CI over datasets (2,000
resamples).
- H1: normalised RMSE_SC correlates negatively with the target.
- H2: d_spec correlates positively with the target.
A hypothesis is supported if its CI excludes zero in the predicted
direction. It adds value beyond simple descriptors if the partial Spearman
controlling for sparsity and mean interactions per user also has a CI
excluding zero in that direction.

## Secondary analyses (reported in full, labelled exploratory)
- The same tests for P, Recall and MRR at 10, and all four metrics at 20.
- Target log(best / random) and log(most-popular / random).
- Fixed models: LightGCN and EASE in place of best-of.
- Best model per family for each dataset.
- Raw RMSE_SC and the ratings variant.
- |rho| differences between each of our metrics and each baseline, with
  CI.

## Robustness arm 1, full size
Every dataset with at most 1,500,000 interactions after the 5-core filter
is also run in full (no user sampling), same protocol and models. Repeat
the primary tests on this subset and report them next to the 400k results
for the same datasets.

## Robustness arm 2, metric stability (no training)
Compute the predictors and baselines at budgets 200k and 400k, and at
full size where arm 1 applies. Report the Spearman correlation of dataset
rankings between sizes for each metric.

## Notes
- The sampling rule was chosen on ml-1m, yelp2022, anime and Amazon_Books
  by looking only at model margins over most-popular, never at the
  predictors.
- With about 23 datasets, correlations weaker than roughly 0.4 cannot be
  detected.
- All models use default hyperparameters; this applies equally to every
  dataset and is a stated limitation.

## Clarification (2026-12-04, before any correlation with performance was computed)
Recency weighting. Following the paper, time-weighted sampling applies only to
value-shuffled entries; relocated entries are sampled uniformly.
- Primary predictors (binary training matrix, alpha = 0): uniform sampling for every
  dataset, with or without timestamps (time_sampling off).
- The recency-weighted binary values are kept as a secondary column (*_binary_recency).
  In the Experiment 1 code the recency probabilities are used only to choose the
  value-shuffled entries; with alpha = 0 there are none, relocated entries are drawn
  uniformly and the probabilities consume no random numbers, so the two are expected to be
  identical (checked bitwise on two instances; equality is checked on every instance).
- Ratings variant (alpha = 0.7): time-weighting kept for the value-shuffled part, relocated
  part uniform, as the paper describes.

## Amendment (2026-12-05, before any correlation with performance was computed)
Additional datasets, chosen for domain coverage and practical size, without any
performance information: Gowalla, Foursquare, Tmall, Retailrocket, Ta Feng, MIND and
Amazon_Electronics. Same protocol, size rule and exclusion rule as the original 27.
- Where a dataset has several variants, the one with the most interactions is used. The
  RecBole download server (S3) refuses every request (HTTP 403, checked 2026-12-05), so
  the choice is among the copies on the server:
  gowalla (RecBole gowalla.inter, 3.98M rows);
  foursquare_TKY (the NYC variant is smaller and not obtainable);
  tmall-buy (tmall-click, which would be larger, cannot be obtained);
  retailrocket-view (RecBole merged view file, 2.13M user-item pairs; checked against the
  raw Retailrocket events: same pairs, counts sum to all 2,664,312 views; after dropping
  duplicate pairs the merged and not-merged variants give the same pairs);
  ta-feng; mind (the copy already on the server); Amazon_Electronics (43.4M rows).
- Interactions: MIND keeps clicked impressions only (label = 1); shown-but-not-clicked
  impressions (label = 0) are not interactions. Other additions: every row is an
  interaction (count / amount / click_times / num_repeat columns are not used as ratings).
  Only Amazon_Electronics has ratings (ratings variant computed for it).
- Column mapping: ta-feng customer_id -> user, product_id -> item, transaction_date ->
  timestamp (day resolution; ties broken by the seeded shuffle); foursquare venue_id ->
  item; retailrocket visitor_id -> user.
- Backups, in order, used only if an addition cannot be obtained or fails the size rule:
  KGRec-music, Amazon_Clothing_Shoes_and_Jewelry, Alibaba-iFashion.

## Clarifications (2026-12-05, before any correlation with performance was computed)
1. Best-of-models is defined per analysis set. Primary analysis: the models that complete on every
   instance of the 20 main datasets. Extended analysis (main + additions): the models that complete
   on every instance of the 27 datasets. Both model lists are reported.
2. In the full runs (main, additions, arm 1), a single model run that exceeds 90 minutes counts as a
   failure of that model on that instance, and is logged with its time.

## Note (2026-12-05, before any correlation with performance was computed)
Reuse of timing runs. The timing-run results of the 16 surviving models on lastfm__b400k_s0,
GoodReads__b400k_s1 and DianPing__b400k_s1 are reused as their main-run results (copied from
runs_timing/ to runs/). They were produced with the same code, splits, settings and seed as the main
run; their only difference, the 45-minute limit, was not reached by any of them (longest 2,269 s).
Main run started 2026-12-05 on the 20 main datasets (largest catalogs first), then the additions,
then arm 1. Projection re-checked after 10 complete instances; the run stops only if the projected
main-run total exceeds 36 hours.

## Second extension (declared 2026-12-07, after the primary results on the 20 main datasets were seen)
Second extension (declared 2026-12-07, after the primary results on the 20 main datasets were seen).
Adds the three backups named in the first extension, in their stated order: KGRec-music,
Amazon_Clothing_Shoes_and_Jewelry, Alibaba-iFashion. If one fails the size rule, the replacements
are, in order: KGRec-sound, Amazon_Home_and_Kitchen. Processing, models, predictors and tests are
identical to the first extension. Reporting: primary (20), pre-declared extension (27), follow-up
(30), as three separate lines; also the three new datasets alone.
