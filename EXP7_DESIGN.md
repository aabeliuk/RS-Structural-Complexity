# Experiment 7: rewiring (Experiment 3) extended to the 10 added datasets. Pre-specified design (2026-12-21 12:20 -03)

Committed before any rewired file at q < 1, any SC_rank value on a rewired matrix and any model fit on a rewired
file of the added datasets (see "State of knowledge" below). Deviations go to EXP7_DEVIATIONS.md.

## Question
Does the within-dataset response of SC_rank to degree-preserving rewiring, and its tracking of the gain of EASE over
most-popular, seen on the 20 main datasets (Experiment 3 and its readout, results/exp3/readout_report.md), replicate on
the 10 added datasets?

## Data
The 10 added datasets (gowalla, foursquare_TKY, tmall-buy, retailrocket-view, ta-feng, mind, Amazon_Electronics,
KGRec-music, Amazon_Clothing_Shoes_and_Jewelry, Alibaba-iFashion), seed-0 instance (results/exp1_study/splits/
<ds>__b400k_s0.pkl). Validation and test files and the item catalog unchanged; only the training file is modified.
The 20 main datasets enter the report through the stored Experiment 3 results, not recomputed.

## Manipulation (Experiment 3 unchanged)
Degree-preserving rewiring, exp3_rewire.rewire, unchanged code: one seeded chain per dataset (np.random.RandomState(0));
pick two training interactions (u1,i1),(u2,i2) uniformly, replace by (u1,i2),(u2,i1) if u1 != u2, i1 != i2 and neither
new pair is in the user's current training data or in validation/test. Level q = the state when the share of training
rows swapped at least once first reaches q; q = 1 = after 10 x (number of training interactions) accepted swaps.
Levels q in {0.1, 0.25, 0.5, 0.75, 1}, plus q = 0 (the unmodified training file).
Invariants asserted for every file (exp3_rewire.check): per-user and per-item training counts unchanged, no duplicate
pairs, no training pair in validation/test, same row index; item popularity ranking unchanged. Reported: share of
original interactions retained at each q. The q = 1 file must be identical to results/exp4/phase2/<ds>__null_q1.pkl
(same code and seed); asserted.

## Models (Experiment 3 settings)
- EASE, RecBole, reg_weight fixed to the value selected in the main study for the seed-0 instance
  (results/exp1_study/runs/<ds>__b400k_s0__EASE.json), trained on each rewired file at q in {0.1, 0.25, 0.5, 0.75, 1};
  evaluation on the unchanged validation and test sets, catalog = the original training file
  (run_experiments.run_single_experiment, as exp3_train.run_one). q = 0 reuses the main-study EASE run.
- MostPop: as in Experiment 3 (decision of 2026-12-09), the main-study most-popular reference (exp1_study.refs)
  recomputed for every rewired training file, evaluated on the unchanged test set.
- Compute: RecBole's CPU path (the path of the main-study q = 0 runs; the GPU path of Experiment 3 agreed with it within
  1e-3, EXP3_DEVIATIONS 2026-12-09 12:30), because both GPUs are currently occupied by other users' jobs. 4 BLAS threads.
  One worker for the 5 catalogs above 25,000 items (gowalla, tmall-buy, Amazon_Electronics,
  Amazon_Clothing_Shoes_and_Jewelry, Alibaba-iFashion), one run at a time; a second worker for the other 5.
  One process per run; time limit 4 hours (the main-study Alibaba-iFashion EASE run took 66 minutes on an idle
  machine, close to the 90-minute limit of Experiments 3 and 6); a failure is recorded and re-run unchanged once.

## Measurements at each q (q = 0 included)
- SC_rank as defined in the paper: binary training matrix, k = 50 (cap min(n, m)/4, not binding on any dataset),
  p = 0.1, 5 perturbations, relocation on, np.random.seed(42), corrected reconstruction U S~ V':
  mean over the 5 draws of log(R1mic(corrected) / R1mic(item popularity of M_P)) (exp3_readout.run_df with k = 50,
  identical to exp5.metric_df). Alignment check: SC_rank at q = 0 reproduces the stored value (exp5.stored_metric).
- From the same draws: rank-based uncorrected (plain U S V', same log ratio) and popularity recovery (R1mic of item
  popularity, raw).
- Predictors of the main study (exp3_rewire.predictors): raw RMSE_SC, SVD RMSE (in-sample SVD error),
  normalised RMSE_SC, d_spec. Alignment: q = 0 reproduces instances.csv; q = 1 reproduces the Phase 2 null values.
- Gain: log(EASE NDCG@10(q) / most-popular NDCG@10(q)) on the unchanged test set, most-popular recomputed per file.

## Confirmatory test H16 (10 added datasets)
For each added dataset, Spearman correlation across the six levels (q = 0 included) between SC_rank and the gain.
Statistic: mean of the 10 within-dataset correlations, bootstrap 95% CI over datasets (2,000 resamples, seed 0).
Test: one-sided exact sign-flip test over datasets (all 2^10 sign assignments of the 10 correlations; p = share with
mean >= the observed mean). Supported if p < 0.05. Predicted sign: positive. A correlation that is undefined
(constant series) counts as 0. Single test, no multiplicity adjustment.

## Readout analysis (exploratory), reported for the 20 main, the 10 added and the 30 pooled
For each measure: SC_rank, rank-based uncorrected, popularity recovery, raw RMSE_SC, in-sample SVD error, normalised
RMSE_SC, d_spec:
- mean within-dataset Spearman with the gain (6 levels), bootstrap 95% CI over datasets;
- number of datasets with the expected sign. Expected signs with the gain: SC_rank +, rank-based uncorrected +,
  d_spec + (Experiment 3 H8: d_spec falls with q), normalised RMSE_SC - (H9), raw RMSE_SC -, SVD RMSE -,
  popularity recovery - (more of the hidden interactions recovered by popularity alone = less left for
  personalisation);
- shift under full rewiring: mean over datasets of (value(q = 1) - value(q = 0)) / SD, SD = between-dataset SD
  (ddof 1) of the q = 0 values over the same set as the row (20, 10 or 30), as in exp3_readout.
20-main values: stored Experiment 3 readout (results/exp3/readout/, k = 50) and ease_targets.csv; not recomputed.
Also: per-dataset curves of SC_rank and the EASE gain against q, as a CSV, for the 30 datasets.

## State of knowledge at declaration
- Seen: all Experiment 3 results on the 20 main datasets (H7-H9 and the readout, including the SC_rank tracking above);
  SC_rank, the gain and the predictors of the added datasets at q = 0; Experiment 4 Phase 2 on the added datasets.
- At q < 1: no rewired file, no SC_rank value, no predictor and no model has been computed for any added dataset.
- At q = 1: the fully rewired file exists for all 10 added datasets (Experiment 4 Phase 2,
  results/exp4/phase2/<ds>__null_q1.pkl, same code and seed), with the main-study predictors computed on it
  (normalised RMSE_SC, d_spec, SVD RMSE, raw RMSE_SC, effective rank, d_spec_rel, d_spec_norm) and reported only through
  the null-corrected differences of H10b/C8; retained share at q = 1: 0.1%-5.3%. No SC_rank value (rank-based readout)
  and no model (EASE or other) was computed on it; its most-popular reference was computed inside the invariant check
  (exp3_rewire.check) but not stored or looked at.
