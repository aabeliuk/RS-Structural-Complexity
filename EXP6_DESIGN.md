# Experiment 6: extension of the application analyses to all 30 datasets (pre-specified, 2026-12-16)

Written and committed before any computation listed below. The earlier Experiment 6 work (Part 1 rank-based
scores, Part 2 selection rules and long-tail evaluation, Part 3, pop_tail; exp6_rankscore.py, exp6_train.py,
exp6_report*.py) was exploratory, on the 20 main datasets only, and stays exploratory.

## Scope
Test bed: the 30 datasets of Experiment 1. 20 main: Amazon_Books, Amazon_Grocery_and_Gourmet_Food,
Amazon_Movies_and_TV, BeerAdvocate, Behance, DianPing, Food, GoodReads, RateBeer, RentTheRunway, Twitch-100k,
anime, book-crossing, lastfm, ml-1m, netflix, pinterest, steam, yahoo-music, yelp2022. 10 added: gowalla,
foursquare_TKY, tmall-buy, retailrocket-view, ta-feng, mind, Amazon_Electronics, KGRec-music,
Amazon_Clothing_Shoes_and_Jewelry, Alibaba-iFashion.

Nothing already reported on the 20 main datasets is recomputed or overwritten. All new outputs go to
results/exp6/ext30/ (plus results/exp6/per_dataset_30.csv and EXP6_REPORT.md). The pre-specified results on the
20 main datasets (H3-H6, H11-H13 and the rest) stand as reported.

## Identical protocol
Protocols, scores, rules, rates, hyperparameters and metrics are those used on the 20 main datasets. No tuning on
the 10 added. Specifically:
- Instance: the seed-0 instance of Experiment 1 (<dataset>__b400k_s0), train/validation/test unchanged, as in
  Experiment 2 on the 20 (EXP2_DESIGN.md: "seed-0 instance"). Seeds 1 and 2 are not used by Experiment 2 on the 20
  and are therefore not used here.
- Noise injection: exp2_scores.inject (per user round(r n_u) rows replaced; popularity-proportional r = 0.1, 0.2,
  0.3; uniform r = 0.2; seed 0).
- Scores (higher = noise): SC, SVD-heldout, SVD-insample, Sim, popularity, BPR loss, CE loss (Experiment 2
  definitions); S_rank corrected = 1 - r_corr, S_rank plain = 1 - r_plain, S_rel = -(r_corr - r_pop) (exp6_rankscore.py
  definitions). SC, SVD-heldout and the rank scores come from one held-out rebuild (10 partitions, 3 repetitions,
  alpha = 0 relocation, k = min(50, min(n, m) / 4), compute_perturbation_impact), as in the two scripts.
- Randomness: every draw made by this experiment's code uses its own seeded generator: partitions and relocation
  cells from np.random.default_rng(rep) (rep = 0, 1, 2), relocation drawn uniformly over the empty cells without
  replacement (the same law as the library's sample_zero_forever, re-implemented locally because the library
  function reads the global state; RS_Benchmark is not modified). The global state is reset to a fixed value
  before each library SVD so the SVD start vector is reproducible, and no draw of ours depends on it. Noise
  injection, Random rules and tie-breaks keep their existing dedicated RandomState(seed) instances. Consequence:
  on the 10 added the partitions differ from those a global-state run would have drawn; the law is the same. Check
  (not a result): one main dataset (ml-1m, pop_r20) rescored with the new sampler, AUC of SC compared with the
  stored value; reported, never substituted.
- Selection: per-user budget k_u = max(2, round_half_up(q n_u)), ties at random (seed 0); EASE with reg_weight fixed
  to the main-study choice on the seed-0 instance; fixed test set; RPA against the main-study full-data EASE run.
  EASE on GPU (ease_gpu.py) for catalogs <= 25,000 items, CPU otherwise, as in Experiment 2.
- LightGCN: main-study settings.

## Step 2: Experiment 2 on the 10 added
- Detection: AUC of every score per dataset and noise setting (pop 10/20/30, uniform 20).
- Removal (H5 protocol, EASE): clean (main-study run reused), noisy (pop_r20), SC removal (remove the 20% highest
  SC per user, keep >= 2), random removal (seeds 0-2).
- Selection, EASE, keep 10/30/50/70/90%: SC_low, SC_high, Random (seeds 0-2), Temporal (datasets with timestamps),
  pop_head, pop_tail, CE_low, SVDho_low, Sim, Srank, comb, Srel.
- LightGCN at 50%: SC_low and Random_s0. (On the 20, SVDho_low and Sim were also run; not requested here.)
- A failed run (memory or the 90-minute limit) is logged in EXP6_DEVIATIONS.md and the dataset is kept in every
  table with the missing cell shown.

## Step 3: long tail on all 30
Eligibility rule as used for the 11 datasets (unchanged): (i) catalog of the seed-0 instance <= 25,000 items (the
own-EASE evaluation runs dense on an 8 GB GPU); (ii) full-data long-tail NDCG@10 > 0 (RPA defined). Long tail =
test items outside the top 10% most popular items by clean training counts; own EASE evaluation
(exp6_train.evaluate). Rule (i) is a compute limit, not a property of the long tail; the report lists the datasets
it excludes. Long-tail RPA at 50% for every rule; on the 20 main the long-tail values not yet computed (SC_high,
SVDho_low, Sim, Temporal) are added, existing ones are reused.

## Step 4: H12 on the 10 added
- Old budget samples: RS_Benchmark/sample_dense.create_interaction_based_subsamples (imported, not modified; target
  100,000 interactions, 3 draws, base seed 42, its own global seeding, as for the original samples), written to
  dataset_sampled_100k_added/. Input: the raw file, with the column renames and the MIND clicked-only filter that
  Experiment 1 applies (exp1_study.load), since the sampler cannot apply them.
- Splits and metric: exp1_rerun split; metric = exp5.metric_df (Phase 2 variant), as on the 20.
- Gain on the samples: log(best / most-popular) NDCG@10, best over the Experiment 1 rerun library (12 models, RecBole
  defaults, exp1_rerun.train). Estimated cost (exp1_rerun timings: 12.2 h for 69 instances) is about 6 h for 30
  instances, below 24 GPU-hours, so the full library is trained.
- Reported: direction (metric(400k) - metric(100k) > 0, sign test) on 20, 10 and 30; Spearman(delta metric, delta
  gain) on 20, 10 and 30. Infinite values handled as in EXP5_DEVIATIONS (DianPing): the sign is kept, the mean is
  reported with and without them, the count is stated.

## Step 5: H11 and H13
- H11 already covers all 30 (exp5.py asserts 30); its result is reported with the 20/10 breakdown, unchanged.
- H13: same qualification rule as on the 20 (ratings on the 1-5 star scale in the training file); among the added
  this adds Amazon_Electronics and Amazon_Clothing_Shoes_and_Jewelry. Same test (mean AUC of SC for rating < 3,
  bootstrap CI above 0.5), reported on 7, 2 and 9.

## Hypotheses
Replication on the 10 added (same tests and statistics as on the 20; each judged by its own criterion, as there):
- H3': mean AUC of SC at pop_r20 > 0.5; bootstrap 95% CI over datasets above 0.5.
- H5': SC removal minus random removal (mean of 3 seeds), NDCG@10, EASE; bootstrap CI of the mean above 0.
- H6': SC_low minus Random (mean of 3 seeds) RPA at 50%, EASE; bootstrap CI of the mean above 0.

New confirmatory tests on the 10 added (exploratory on the 20, reported alongside), Holm over the two:
- H14: per dataset, mean over the four noise settings of AUC(S_rank corrected) - AUC(SC); one-sided exact sign-flip
  test of the mean over the 10 datasets (2^10 sign patterns).
- H15: per eligible dataset (Step 3 rule), long-tail RPA of SC_low minus long-tail RPA of pop_head at 50% (EASE);
  one-sided exact sign-flip test of the mean. Secondary: the absolute NDCG@10 difference.
Supported if the Holm-adjusted one-sided p < 0.05 and the mean is positive.

Note on H15 power, stated before any value is computed: at most 5 of the 10 added meet rule (i) (foursquare_TKY,
retailrocket-view, ta-feng, mind, KGRec-music). With n eligible datasets the smallest attainable exact p is 2^-n:
n = 5 gives 0.031, which passes Holm only at the second step (H14 rejected first) and only if all 5 differences are
positive; n <= 4 cannot reach 0.05.

Status of the 10 added (EXP4_DEVIATIONS 2026-12-12): the study owner designates H14 and H15 confirmatory on the 10
added. None of the quantities they test (noise AUCs of any score, S_rank, selection or long-tail results) has been
computed on any of the 10 added before this commit; structural metrics and readouts on them have been (Experiments
1, 4, 5).

## Pooled estimates
Every table is given for the 20 main, the 10 added and the 30 pooled. Pooled estimates: mean with bootstrap 95% CI
over datasets (2,000 resamples, seed 0), labelled pooled. Where a rule or rate was not run on the 20, the pooled
cell is left empty.

## Outputs
results/exp6/per_dataset_30.csv (one row per dataset and analysis, column group = main/added); the noise AUC table,
the RPA-by-rate table, the long-tail table and the H11/H12 summaries for 20, 10 and 30; EXP6_REPORT.md with H3', H5',
H6', H14, H15, all deviations (EXP6_DEVIATIONS.md) and wall-clock cost.

## Amendment 1 (2026-12-16 15:45 -03, decision of the study owner; before any long-tail value was computed on the added datasets)
Long tail (Step 3) and H15:
- Rule (i) of Step 3, the 25,000-item cap, was a compute limit (the own-EASE evaluation ran dense on an 8 GB GPU), not
  a property of the long tail. It is lifted for H15 and for Step 3 on all 30 datasets. Catalogs above 25,000 items
  are evaluated with the same closed form on the CPU (exp4_internal.ease_B, CPU path); everything else in the
  evaluation is unchanged.
- Rule (ii) stays: long-tail RPA is defined only where full-data long-tail NDCG@10 > 0. H15 (primary) is tested on
  the added datasets that pass it: per dataset, long-tail RPA of SC_low minus long-tail RPA of pop_head at 50% kept
  (EASE); one-sided exact sign-flip test of the mean; Holm with H14.
- Secondary outcome for H15 (not in the Holm family): absolute difference in long-tail NDCG@10, SC_low minus pop_head
  at 50% kept, on all 10 added datasets; same one-sided exact sign-flip test.
- The 20 main datasets: the 11-dataset result stands as reported. The 8 main datasets newly included by lifting the cap
  (Amazon_Books, Amazon_Grocery_and_Gourmet_Food, Amazon_Movies_and_TV, DianPing, Food, Twitch-100k, book-crossing,
  yelp2022) are exploratory, reported separately, then pooled with a label.
- The report lists the datasets that fail rule (ii), main and added.
- The power note of the original design (at most 5 eligible added datasets) no longer applies; the number of added
  datasets passing rule (ii) is reported.

Selection grid on the added datasets (Step 2) equals the grid on the 20 main datasets (EASE):
- SC_low, SC_high, Temporal (datasets with timestamps), Random (seeds 0-2) at 10/30/50/70/90%;
- SVDho_low, Sim, pop_head, CE_low at 50/70/90%;
- Srel, comb, Srank, pop_tail at 50/70%.
The queue launched on 2026-12-16 also contains cells outside this grid (SVDho_low, Sim, pop_head, CE_low at 10/30%;
Srel, comb, Srank, pop_tail at 10/30/90%). Cells already run are kept and reported separately, outside every table that
compares with the 20 main; the remaining ones are moved to the end of the queue. No hole on the main datasets is
filled.

## Amendment 2 (2026-12-16 16:20 -03, decision of the study owner)
- Selection grid: the 200 out-of-grid cells listed in amendment 1 are dropped (none had been run). The grid on the
  added datasets is exactly the main grid: SC_low, SC_high, Temporal (the 8 added datasets with timestamps), Random
  (seeds 0-2) at 10/30/50/70/90%; SVDho_low, Sim, pop_head, CE_low at 50/70/90%; Srel, comb, Srank, pop_tail at 50/70%.
  Total: 490 EASE selection runs (8 x 50 + 2 x 45), 50 removal runs, 20 LightGCN runs (560).
- H12 (stated before any H12 value on the added datasets was computed): as pre-specified, delta-gain uses the best
  model on validation NDCG@10 among the 15-model main library on the 400k side and among the 9 models of
  exp1_relative.BEST_SET (BPR, CDAE, DMF, ItemKNN, LightGCN, MultiDAE, NeuMF, RecVAE, SGL) on the 100k side; the
  added datasets follow this unchanged. Exploratory sensitivity analysis, from stored runs: the 400k side restricted
  to the same 9 models (best on validation among them). Reported for 20, 10 and 30, side by side: Spearman(delta
  metric, delta gain) 15-vs-9 and 9-vs-9; how often EASE is the selected model on the 400k side; the mean change in
  the 400k gain when EASE and the other 5 models outside the 9 (SpectralCF, NGCF, SimpleX, MultiVAE, NCEPLRec) are
  removed. The direction test (metric(400k) > metric(100k), sign test) on 20, 10 and 30. H12 as pre-specified stands.
- Final noise table: H3 (mean AUC of SC) and AUC(S_rank corrected) - AUC(SC) per noise setting and averaged, for 20,
  10 and 30, with the datasets where the difference is negative in any setting.
