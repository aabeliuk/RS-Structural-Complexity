# Experiment 5, pre-specified design (2026-12-15)

Committed before anything below is computed. No model training in A, B or D. C is not part of this design.

## Metric (used throughout)
The readout-study Phase 2 variant: pooled recall (R1mic) of the removed interactions, relocation on (the
paper's alpha = 0 perturbation), corrected singular values (sigma~_j = ||M v_j||), as
log(R1mic / R1mic of item popularity); k = 50 capped at min(n, m) / 4, p = 0.1, 5 draws
(np.random.seed(42), the library's perturbation code, the Phase 1 readout code). For the seed-0 instances of
the 30 datasets the value is the mean over the first 5 of the stored Phase 1 / Phase 2 draws (identical
draws); a reproduction check recomputes it on 2 datasets and must match exactly.
Bootstrap CIs: 2,000 resamples over datasets, seed 0.

## H11 (A, benchmark discrimination), 30 datasets
From the stored main-study runs (the 15 models of the follow-up best-of set), per instance:
- spread = SD across the 15 models of log(NDCG@10 model / most-popular NDCG@10) (test);
- n_beat = number of models with NDCG@10 > 1.05 x most-popular NDCG@10;
each averaged over the dataset's seeds.
Prediction: the metric correlates positively with both. Test: one-sided Spearman (alternative positive),
30 datasets, Holm over the two. Supported if the Holm-adjusted p < 0.05 with a positive rho.
Also reported: bootstrap 95% CIs; partial Spearman controlling for popularity Gini, and for sparsity.

## H12 (B, subsample check)
Datasets: those of the first rerun (exp1_rerun) that are also in the main study (20 datasets).
Training matrices: (i) exp1_rerun 100k-interaction samples (results/exp1_rerun/splits/<ds>_sample<n>.pkl,
all stored samples); (ii) main-study user-complete 400k samples (all seeds); (iii) full size where arm 1
has them. The metric is computed on each training matrix and averaged per dataset and type.
Gains: (i) the stored exp1_rerun relative gain log(best NDCG@10 / most-popular NDCG@10)
(results/exp1_rerun/relative/per_instance_best-of.csv), mean over samples; (ii) the main-study primary
target; (iii) the arm 1 target.
Prediction: within dataset, metric(400k) > metric(100k), and the within-dataset difference in the metric
(400k minus 100k) correlates positively with the difference in the gain (400k minus 100k).
Tests: one-sided sign test on the metric difference (binomial, alternative more positives); one-sided
Spearman of the two differences. Holm over the two; supported if both Holm-adjusted p < 0.05 with the
predicted sign. Full size is reported descriptively (full vs 400k).

## H13 (D, natural noise)
Datasets: the 20 main datasets with stored Experiment 2 clean-data scores (results/exp2/scores/<ds>__clean.pkl,
computed on the binary seed-0 training matrix without ratings). An interaction is labelled noise if its
rating < 3. The rule is applied only to datasets whose training file carries explicit ratings on a 1-5 star
scale. Excluded and listed with their scale: datasets without ratings in the training file; 0-5 scales where
0 records an interaction without a star rating (Food, GoodReads); other scales (RentTheRunway 2-10, anime
-1-10, book-crossing 0-10, yahoo-music 0-255). The number of qualifying datasets is reported before any AUC.
Per dataset: AUC of the stored SC score (higher = noise) for these labels; the same for the stored baselines
(SVD-heldout, SVD-insample, CE loss, item similarity, popularity).
Prediction: mean AUC of SC across the qualifying datasets > 0.5. Test: bootstrap 95% CI of the mean AUC and
one-sided t test of AUC - 0.5; supported if the CI lies above 0.5. Baselines and paired differences
(SC minus each baseline) reported descriptively.
