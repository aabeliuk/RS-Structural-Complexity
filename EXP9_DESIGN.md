# Experiment 9: the correction-only reconstruction as a recommender (pre-specified design, 2026-12-30)

Committed before any computation. Deviations go to EXP9_DEVIATIONS.md. Nothing under results/exp1_study or results/exp4 is
written; outputs go to results/exp9/.

## Question
Does U (S~ - S) V' (correction-only), which recovers hidden training interactions at a level that stays flat as the rank
grows, (i) rank test items as well as PureSVD at its best rank, and (ii) remove the need to choose the rank?

## Data
Main-study instances, seed 0: results/exp1_study/splits/<ds>__b400k_s0.pkl (per-user 80/10/10 train/validation/test
split of the 400k sample; catalog = sp['items']). 30 instances: 20 main datasets (Stage 1) and 10 added datasets
(Stage 2; gowalla, foursquare_TKY, tmall-buy, retailrocket-view, ta-feng, mind, Amazon_Electronics, KGRec-music,
Amazon_Clothing_Shoes_and_Jewelry, Alibaba-iFashion). M = binary training matrix (exp1_rerun.exp1.convert_to_sparse_matrix).

## Perturbations (p = 0.1, 3 per instance)
- Primary, relocation off: np.random.seed(42); per draw np.random.choice of int(0.1 nnz(M)) training interactions,
  removed (M^P = M without them); then the library's in-stream SVD at k = min(50, min(n, m)/4)
  (compute_perturbation_impact), so that the random stream and therefore the draws are exactly draws 0-2 of the
  relocation-off readout study (exp4_readouts.py, Phase 1).
- Secondary, relocation on (the paper's variant): the same, with each removed interaction moved to a random cell empty in
  M (sample_zero_forever); draws 0-2 of the SC_rank draws (exp5.metric_df, exp_csweep.py).
- Each variant restarts at seed 42. Delta M = M - M^P (+1 at hidden cells; -1 at relocated cells when relocation is on).

## Decompositions and scores (all from M; nothing from validation or test)
Per perturbation, one reference decomposition of M^P, as in exp_csweep.py: dense SVD (numpy, float64) where
min(n, m) <= 6000 (gives every k and full rank); otherwise ARPACK svds (float64) with the top min(2000, min(n, m) - 1)
triplets. Rank k = the leading k triplets. Per direction: sigma_i (M^P), sigma~_i = ||M v_i||.
Weights per direction and the score matrix U_k diag(w) V_k':
  (a) PureSVD: the same decomposition of M itself (no perturbation), w = sigma(M).
  (b) uncorrected: w = sigma.          (c) corrected: w = sigma~.
  (d) correction-only: w = sigma~ - sigma.        (e) hold-out bilinear: w_i = u_i' (Delta M) v_i.
  For (b)-(e) the score matrix is the mean over the 3 perturbations of that variant.
Grid: k in {10, 20, 50, 100, 200, 500, 1000, 2000} (capped at min(n, m) - 1), plus full rank (k = min(n, m)) where
min(n, m) <= 6000 (13 datasets). Largest k = full rank where available, else 2000.
Scoring is batched by users (blocks of at most 1,000 users), accumulated over rank blocks so every k is evaluated from
one pass; scores in float32.

## Evaluation (main-study conventions, exp1_rerun.most_popular_reference applied to score-based rankings)
Full ranking over the catalog. Validation: positives = validation items, the user's training items excluded. Test:
positives = test items, training and validation items excluded (an excluded item that is also a positive stays a
candidate, as in the reference code). Ties broken by catalog order (stable sort). Items absent from training score 0 for
every method. Metrics, per user and averaged over users with positives: NDCG@10 (primary), Recall@10 (hits / positives),
NDCG@20; on validation and test. Check before any use: the evaluator applied to item-popularity scores reproduces the
stored most-popular values (mostpop_* in instance_table_followup.csv) on all 30 instances.

## Rank choice
For each method and instance: best k = the k with the highest validation NDCG@10 (ties: the smaller k); largest k as above.

## Step 1: reproduction check (lastfm, ml-1m), before Stage 1
- PureSVD at k = 50: test NDCG@10 reported next to the stored models of the same instance (EASE, ItemKNN, best of 15,
  most-popular); expected between most-popular and the best model (sanity check, no threshold).
- Pooled recovery of the hidden interactions (exp4_partB.pooled: candidates = items not in M^P, top |H_a| per user) for
  (b), (c), (d) at k = 50 and full rank, relocation on, per draw, against the stored draws 0-2 of: results/exp4/csweep/
  <ds>.json (b and c; k = 50 reference rows and full) and results/exp4/ksweep/lastfm.json, results/exp4/ksweep2/
  ml-1m.json (d; ml-1m full rank has 2 stored draws). (csweep_values.csv holds only draw means and no (d), hence the
  per-draw JSON.) Pass if max |difference| <= 1e-3. Also the relocation-off draws: R1mic of (b) and (c) at
  k = min(50, min/4) against results/exp4/readouts/<ds>.json, draws 0-2. If any check fails: stop and report.

## Stage 1 (exploratory, 20 main datasets): both perturbation variants, all five methods
Freeze rule, fixed now: among the four correction-only candidates {relocation off, on} x {(d), (e)}, freeze the one with
the highest mean over the 20 datasets of validation NDCG@10 at the largest k. If the best candidate is within 1% (relative)
of relocation-off (d), freeze relocation-off (d) (the primary). The choice is written into this file as a dated
amendment, committed and pushed before any computation on the 10 added datasets.

## Stage 2 (confirmatory, 10 added datasets): the frozen variant only
Methods: PureSVD (a) and the frozen correction-only; (b) and (c) of the same perturbations are computed at no extra
decomposition cost and reported descriptively. Per dataset, test NDCG@10:
- H17: d_j = CO(largest k) - PureSVD(best k) > 0.
- H18: r_j = CO(largest k) / CO(best k); mean(r_j - 0.95) > 0.
- H19: q_j = PureSVD(largest k) / PureSVD(best k); mean(0.5 - q_j) > 0.
Each: one-sided exact sign-flip test over the 10 datasets (all 2^10 sign assignments of the paired values; p = share with
mean >= observed); Holm over the three at alpha = 0.05. Reported with the mean, bootstrap 95% CI (2,000 resamples over
datasets, seed 0) and the number of datasets with the expected sign. Exploratory: the same statistics on the 20 and the 30.

## Descriptive (no test)
Ratio of CO (frozen variant, largest k) test NDCG@10 to EASE, to ItemKNN, and to the best of the 15 follow-up models
(stored runs of the same instance: results/exp1_study/runs/<inst>__<model>.json; best of 15 from
instance_table_followup.csv). Median ratio to EASE >= 0.9: "competitive"; < 0.75: "not competitive"; in between:
"intermediate". Also median, range, and number of datasets at or above 0.9, for each reference, on 20, 10, 30.

## By-product (exploratory)
SC_rank with correction-only at the largest k: mean over the 3 perturbations of the frozen variant of
log(R1mic(CO) / R1mic(popularity of M^P)), pooled recovery of the hidden interactions; and at k = 50 for comparison.
Spearman with the gain (log best / most-popular NDCG@10, dataset_table_followup.csv) on the 30, bootstrap CI, next to
the stored +0.89 (SC_rank: corrected, k = 50, relocation on, 5 draws). The protocols differ (3 draws; the frozen
variant's relocation setting); stated with the result.

## Cost (estimate from the rank sweep's measured per-draw times, 3 parallel processes)
Stage 1: 20 instances x (2 variants x 3 perturbations + PureSVD) = 7 decompositions each; Stage 2: 10 x 4. About 65
process-hours, about 22 h wall-clock with 3 processes (largest instance, DianPing, about 5 h); median instance 2.6 h;
ml-1m 0.15 h. Memory: up to about 6-8 GB per instance (3 decompositions + PureSVD held as float32, ARPACK workspace,
1,000-user score blocks over up to 40,682 items for 5 methods). The rank sweep's decompositions were not stored (only
sigma, sigma~), so none can be reused; its per-draw recoveries serve as the Step 1 check.

## Report: results/exp9/report.md
Per-dataset test NDCG@10 at best k and largest k for (a)-(e) next to EASE, ItemKNN, best of 15, most-popular; mean test
NDCG@10 against k per method (20, 10, 30); H17-H19; descriptive ratios; by-product; run time per instance next to the
stored EASE run time.

## Amendment 1 (2026-12-31, after Step 1, before Stage 1; study owner's decision)
Step 1 showed that at full rank U S V' reproduces the matrix to 1e-13, so PureSVD (a) and uncorrected (b) at full rank
rank the candidates on rounding noise (EXP9_DEVIATIONS.md, 2026-12-31 00:40). Changes:
- Largest k = min(2000, min(n, m) - 1) for every method and dataset, in H17-H19, the descriptive ratios and the
  by-product. On the 10 Stage 2 datasets this is k = 2000 throughout (smallest min(n, m) = 2,287). In Stage 1 it is one
  below full rank on lastfm (1,858) and netflix (1,957).
- Full rank (min(n, m) <= 6000) stays in the curves for (c), (d), (e) only; (a) and (b) at full rank are reported as
  undefined. Best k is chosen over the finite grid plus full rank for (c), (d), (e), over the finite grid for (a), (b).
- Step 1 criterion: (b) at full rank is excluded (not reproducible by construction); every other comparison is exact.
- Stage 1 freeze rule unchanged, with "largest k" as amended.
Nothing else changes; no Stage 1 or Stage 2 value had been computed (lastfm and ml-1m, run for Step 1, are reused).

## Amendment 2 (2026-12-31, study owner; supersedes amendment 1 where they differ; committed before Stage 1)
1. Largest k is the same for every method and never full rank: k_max = the largest grid value in
   {10, 20, 50, 100, 200, 500, 1000, 2000} strictly below min(users, items) of the training matrix. H17, H18, H19, the
   descriptive ratios and the by-product use k_max. The grid contains no capped values (no k = min(n, m) - 1).
   k_max = 2000 on all 10 Stage 2 datasets (smallest min(n, m) = 2,287); in Stage 1, k_max = 1000 on lastfm (1,859)
   and netflix (1,958), 2000 elsewhere.
2. Full rank is removed from the hypotheses and from the grid of (a) PureSVD and (b) uncorrected: at full rank both
   equal the matrix they were computed from and are zero on every candidate, so they define no ranking. No metric is
   computed or reported for them there; tables say "undefined (all candidates tied)".
3. Full rank is kept, descriptively only, for (c), (d), (e) on the datasets with min(users, items) <= 6000, in a
   separate table. At full rank (c) and (d) rank the candidates identically (U S V' = M^P is zero on every candidate, so
   U S~ V' = U (S~ - S) V' there); they are reported as one row.
4. Safeguard for every method and rank: a user is "tied" if the range (max - min) of the candidate scores is at most
   1e-9 times the range of the user's scores over the whole catalog (or that range is 0). If more than 1% of the
   evaluated users are tied for a method, rank and split, the cell is reported as undefined (stated in the report).
5. Best k is chosen over the grid values below min(n, m), plus full rank for (c)-(e) where computed.
Step 1: the six failures ((b) at full rank) are expected and are not failures of the code; the 41 other checks stand.

## Amendment 3 (2026-12-31 19:45 -03): variant frozen after Stage 1, before any computation on the 10 added datasets
Freeze rule applied as fixed in this file (mean validation NDCG@10 at k_max over the 20 main datasets;
results/exp9/stage1_report.md):
  relocation off, (d) correction-only   0.06164  (primary)
  relocation off, (e) hold-out bilinear 0.06591
  relocation on,  (d) correction-only   0.07537  (highest; +22.3% over the primary, beyond the 1% margin)
  relocation on,  (e) hold-out bilinear 0.07354
FROZEN for Stage 2: correction-only (d), U (S~ - S) V', perturbations WITH relocation (the paper's variant; draws 0-2 of
the SC_rank draws), 3 perturbations, scores averaged. Stage 2 computes PureSVD (a) and this variant (with (b), (c), (e)
of the same perturbations reported descriptively). H17-H19 as specified, at k_max = 2000 on all 10 added datasets.
