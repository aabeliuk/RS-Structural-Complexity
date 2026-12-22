# Experiment 8: perturbation-size sweep and alternative ranking readouts on the 10 added datasets (design, 2026-12-22)

EXPLORATORY in full: no new hypothesis and no test; intervals are descriptive. Committed before any computation.
Deviations go to EXP8_DEVIATIONS.md. No recommender is trained: only SVDs of the seed-0 training matrices.

## Purpose
Report two analyses that exist on the 20 main datasets on all 30 (20 main + 10 added: gowalla, foursquare_TKY,
tmall-buy, retailrocket-view, ta-feng, mind, Amazon_Electronics, KGRec-music, Amazon_Clothing_Shoes_and_Jewelry,
Alibaba-iFashion), with the code and settings that produced the 20-dataset results, unchanged.

## Inventory of the existing analyses
A. Perturbation-size sweep: exp4_stability.py (results 12e634c).
   Data: seed-0 400k training file, binary. Relocation on. For each p in {0.05, 0.1, 0.2, 0.3, 0.5}:
   np.random.seed(42) reset at the start of each p; 5 draws of int(p * nnz) interactions relocated to cells empty in M
   (sample_zero_forever); per draw k = 50 first, then k = 200 with the random state restored (exp4_ksweep.svd_nocap, no
   rank cap); at p = 0.1 also the full spectrum on the first 2 draws where min(n, m) <= 6000 (c_j only).
   Stored per (p, k, dataset), mean over draws: pooled recall (exp4_partB.pooled, R1mic) of the plain U S V', corrected
   U S~ V' and correction-only U (S~ - S) V' reconstructions and of item popularity; c_mean = mean c_j; c_top5 = mean of
   c_j over the 5 leading directions, c_j = s~_j / s_j.
   Files: results/exp4/stability/<ds>.json, stability_psweep.csv, stability_counts.csv, stability_report.md.
   stability_psweep_correlations.md was computed from stability_psweep.csv without a saved script: score =
   log(mean recall / mean popularity recall) over the 5 draws; Spearman with the target; bootstrap 95% percentile CI over
   datasets, 2,000 resamples, seed 0, the same resamples for every score. Reproduced here by exp8.py from the CSV.
B. Alternative ranking readouts: exp4_readouts.py (Phase 1, results 12d05db).
   k = min(50, min(n, m) / 4), p = 0.1, np.random.seed(42), 10 draws, relocation off and on (separate runs);
   compute_perturbation_impact; scores: corrected (S~), plain (S, correction off), item popularity of M_P (tie jitter seed 0).
   Measures: R1 per-user recall averaged over users; R1mic pooled recall; R2 AUC of the hidden entries against an equal
   number of never-observed cells (uniform, RandomState(500 + draw)); R3 precision of the global top-L candidate entries
   (Lu et al.); R4 (relocation on only) AUC of hidden against relocated entries. Each raw and as the mean over draws of
   log(measure / the same measure for popularity). Spearman with the target via exp1_study_analysis.corr (bootstrap CI,
   2,000, seed 0). Files: results/exp4/readouts/<ds>.json, readouts_phase1.csv, readouts_phase1_values.csv,
   readouts_phase1_report.md.
   On the 10 added, relocation on, the same function was already run (exp4_readouts_phase2.py, results/exp4/
   readouts_phase2/); only log(R1mic corrected / R1mic popularity) was reported (Phase 2 confirmatory test). The other
   measures in those files were never reported or looked at.
Target (both): log(best NDCG@10 / most-popular NDCG@10) on test, best = the validation-NDCG@10-selected model among
the 15 models of the follow-up best-of set, dataset value = mean over seeds;
results/exp1_study/analysis/dataset_table_followup.csv, column log_best_mp_ndcg@10 (identical to the main table on the
20 main datasets).

## Step 1: reproduction before any run on the added datasets
Re-run both analyses unchanged on 2 main datasets (lastfm, ml-1m) into results/exp8/repro/ and compare with the stored
JSON draw by draw: max |difference| over every stored number. Proceed only if the stored values reproduce (expected:
exactly, or within floating-point noise of order 1e-6 or below; a larger difference stops the run and is reported).
Also: the correlation table of stability_psweep_correlations.md and the target column of readouts_phase1.csv are
recomputed from the stored values by exp8.py and must match.

## Step 2: runs on the 10 added datasets (code unchanged; only the dataset guard and the output folder differ)
- exp4_stability.run (MAIN guard widened to the 10 added; output results/exp8/stability/<ds>.json).
- exp4_readouts.run_dataset with relocation off and on (guard widened; output results/exp8/readouts/<ds>.json).
  The relocation-on run must reproduce results/exp4/readouts_phase2/<ds>.json exactly (additional check).
- Nothing under results/exp4 is overwritten. Combined 30-dataset files are written to results/exp8/:
  stability_psweep_30.csv, readouts_values_30.csv.

## Step 3: report (results/exp8/report.md), for the 20 main, the 10 added and the 30
- For each p (k = 50; k = 200 also reported): Spearman with the target of log(recall / popularity recall) for the
  plain, corrected and correction-only reconstructions, 95% bootstrap CI (2,000 resamples over datasets, seed 0, the
  same resamples for every score within a set).
- Mean c_j over the 5 leading directions for each p at k = 200, over the 30 (and 20, 10), next to 1 / (1 - p).
- For each readout R1, R1mic, R2, R3 (and R4), raw and log ratio to popularity, corrected and correction off,
  relocation on (the paper's setting; relocation off also reported): Spearman with the target on 20, 10 and 30 with CI.
- Undefined values: a draw in which a score recovers nothing gives log(0); the definitions are kept (mean over draws
  of the log for the readouts; log of the ratio of draw-mean recalls for the sweep), every non-finite dataset value is
  listed, and it enters the Spearman correlation at the lowest rank (no imputation, no exclusion).
- Wall-clock cost.
