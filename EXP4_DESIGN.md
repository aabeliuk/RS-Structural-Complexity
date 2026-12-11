# Experiment 4, design (2026-12-09)

## Purpose
Experiment 1 showed that normalised RMSE_SC and d_spec largely track
popularity concentration and density. This experiment defines candidate
metrics that are scale-free and, where stated, corrected against a
degree-preserving null, explores them on the 20 main datasets, and
confirms ONE chosen candidate on the 10 datasets added later, on which no
candidate has been computed.

## Status
Declared after all Experiment 1 results (20, 27, 30 datasets), the
Experiment 2 results to date and the Experiment 3 pilot were seen. Phase 1
is exploratory. Phase 2 is confirmatory for one candidate only.

## Data and target
Seed-0 instance of each dataset, binary training matrix M. Target: the
stored primary target of the main study, log(best NDCG@10 / most-popular
NDCG@10), dataset mean over seeds. No model is trained.
Perturbation: relocation of p = 0.1 of the entries (alpha = 0), as in the
main study, giving M_P; 5 seeded perturbations, results averaged.
Rank k = 50 with the main-study cap.
Null: the fully rewired matrix M_null from the Experiment 3 procedure at
q = 1 (same user and item degrees). Reuse the Experiment 3 files for the
20 main datasets.

## Candidates
C1. Subspace stability (cosine of singular vectors).
    V, V_P = top-k right singular vectors of M and of M_P.
    S = (1/k) * ||V^T V_P||_F^2   (mean squared cosine of the principal
    angles; 1 = subspace unchanged).
C2. Null-corrected subspace stability: S(M) - S(M_null), where S(M_null)
    uses the same perturbation procedure applied to M_null.
C3. Null-corrected normalised RMSE_SC:
    RMSE_SC_norm(M_null) - RMSE_SC_norm(M).
C4. Null-corrected explained variance:
    EV(X) = sum of the top-k squared singular values of X / ||X||_F^2;
    candidate = EV(M) - EV(M_null).
C5. Spectral-shape cosine without the leading component:
    1 - cos(s, s_P), where s and s_P are the singular values 2..k of M
    and of M_P.
Predicted sign with the target for C1 to C4: positive (more structure
beyond the null, or a more stable subspace, means more gain over
most-popular). C5: negative.

## Phase 1: exploration on the 20 main datasets
For each candidate report: the value per dataset; Spearman with the
target with bootstrap 95% CI over datasets; Spearman with popularity
Gini, sparsity, interactions per user, SVD RMSE and normalised RMSE_SC;
partial Spearman with the target controlling for popularity Gini; the
SD across the 5 perturbations relative to the SD across datasets.
Also, as secondary variants for C1 and C2 only: left singular vectors,
and k = 20.
Nothing is computed on the 10 added datasets in Phase 1.

## Decision point
After Phase 1, the authors choose at most ONE candidate (and variant)
with its predicted sign. The choice is appended to this file with the
date BEFORE Phase 2 starts. If no candidate is chosen, Phase 2 does not
run.

## Phase 2: confirmation on the 10 added datasets
(gowalla, foursquare_TKY, tmall-buy, retailrocket-view, ta-feng, mind,
Amazon_Electronics, KGRec-music, Amazon_Clothing_Shoes_and_Jewelry,
Alibaba-iFashion.)
Build M_null for each, compute the chosen candidate once, and report:
- H10: Spearman between the candidate and the target on the 10 datasets,
  with bootstrap 95% CI. Supported if the CI excludes zero in the
  predicted direction.
- For comparison on the same 10: popularity Gini, popularity entropy and
  normalised RMSE_SC.
- Then the pooled 30-dataset correlation and the partial controlling for
  popularity Gini, labelled as pooled exploratory-plus-confirmatory.

## Notes
- With 10 datasets, only a strong relationship (about 0.65 or more) can
  be confirmed. A correct sign with a CI including zero is reported as
  inconclusive.
- The targets of the 10 datasets have been seen; the candidates on them
  have not.

## Amendment (2026-12-09, before the decision point and before any C6/C7 value was computed)
Two further candidates, from Lü et al. (2015) and its supplement.
Perturbation for both: REMOVAL of p = 0.1 of the entries (no relocation);
M_R is the remaining matrix, Delta M the removed entries.

C6. Structural consistency, recovery form. SVD of M_R (k = 50, same cap),
    corrected singular values as in the method, M_tilde = U Sigma_tilde
    V^T. For each user with removed entries, rank all items the user does
    not have in M_R by M_tilde and count how many of that user's removed
    items are in the top L_u, where L_u is the number removed for that
    user. sigma_c = total recovered / total removed. Also the same
    quantity for a most-popular ranking on the same split, and
    C6-gain = log(sigma_c / sigma_c of most-popular).
    Secondary: the same with uncorrected singular values, and at
    k = 200.
C7. Consistency of the spectral corrections. Remove two disjoint sets of
    p = 0.1 each. Using the SVD of the matrix with both sets removed,
    compute the vector of singular-value corrections for each set
    separately. C7 = Pearson correlation between the two vectors, averaged
    over 5 repetitions. Also the cosine similarity of the two vectors.
Predicted sign with the target: positive for C6-gain and C7.
Phase 1 reporting is the same as for C1 to C5. The rule of choosing at
most one candidate for Phase 2 is unchanged.

## Second amendment (2026-12-09, before the decision point)
Exploratory variants, 20 main datasets only:
1. C7 variants: (a) Spearman in place of Pearson; (b) Pearson and
   Spearman on relative corrections, delta sigma / sigma; (c) the same at
   k = 200; (d) excluding the first component.
2. C6 full-spectrum variant, for datasets where min(n_users, n_items) is
   at most 6,000: full SVD of M_R, corrected singular values for all
   components, recovery as defined for C6, and its gain over
   most-popular. Report it next to C6 at k = 50 and k = 200 for the same
   datasets, and the recovery obtained without the correction at each
   rank.
The rule of choosing at most one candidate (and variant) for Phase 2 is
unchanged.

## Third amendment (2026-12-09, before the decision point)
Added after its Phase 1 values on the 20 main datasets had already been seen (Experiment 3 Step 3
report, exploratory null-corrected values: d_spec(q=0) - d_spec(q=1) and the same for d_spec_rel and
d_spec_norm, with their correlations with the primary target, popularity Gini and sparsity).

C8. Null-corrected d_spec: d_spec(M) - d_spec(M_null), with M_null the
    fully rewired matrix (q = 1), same settings as the main study.
    Variants: the same difference for d_spec_rel and d_spec_norm.
    Predicted sign with the target: positive.

C8 is included in the Phase 1 report with the same statistics as the other candidates, and for C8
and its variants also: the partial Spearman with the target controlling for popularity Gini, for
sparsity, and for both; the leave-one-dataset-out range; the same correlations using q = 0.5 as the
null in place of q = 1; the same correlations excluding the datasets that retain more than 15% of
their original interactions at q = 1.
Nothing is computed on the 10 added datasets. The rule of choosing at most one candidate (and
variant) for Phase 2 is unchanged.

## Fourth amendment (2026-12-09, before the decision point)
Exploratory; 20 main datasets only; nothing is computed on the 10 added datasets. The rule of
choosing at most one candidate (and variant) for Phase 2 is unchanged.

C9. Metrics with a degree-preserving perturbation.
Perturbation: select a fraction p = 0.1 of the training interactions at random. Pair them at random
and swap their items, (u1,i1),(u2,i2) -> (u1,i2),(u2,i1), rejecting a swap if either new pair already
exists in the training matrix; redraw partners for rejected interactions until at least 95% of the
selected interactions have been swapped, and report the share achieved. The perturbed matrix M_P has
exactly the same number of interactions per user and per item as M. Assert this for every
perturbation.
Everything else as in the main study: binary matrix, k = 50 with the same cap, SVD of M_P, corrected
singular values sigma_tilde = ||M v||, reconstruction M_tilde, 5 seeded perturbations averaged. Errors
are computed on the perturbed entries with the library's convention, where the removed set is the
original positions of the swapped interactions and the added set is their new positions.
Compute with this perturbation: d_spec, d_spec_rel, d_spec_norm, raw RMSE_SC, SVD RMSE, normalised
RMSE_SC.
Report, in the layout of the Experiment 1 tables:
1. Per dataset: each C9 metric next to its relocation version (the main-study value).
2. Spearman with bootstrap 95% CI for each C9 metric against three targets side by side:
   log(best / most-popular) [primary], log(best / random), and raw best NDCG@10 (exploratory). Then
   the primary target for all 8 metric and cutoff combinations.
3. For each C9 metric: Spearman with popularity Gini, sparsity, interactions per user, with its
   relocation version, and with C8 (null-corrected d_spec); partial Spearman with the primary target
   controlling for Gini, for sparsity and for both; leave-one-dataset-out range.
4. The SD across the 5 perturbations relative to the SD across datasets.
5. Reproduction check: with relocation in place of swapping, the same code path must reproduce the
   stored main-study values on one dataset.
Predicted signs with the primary target, stated before computing: d_spec and its two normalised
forms positive; raw and normalised RMSE_SC negative.

## Final amendment (2026-12-10, before anything is computed on the 10 added datasets)
The decision rule is changed from at most one candidate to exactly two, tested with a Holm correction
over the two. Reason: Phase 1 produced two candidates of different kinds. No further candidates or
variants will be added.

Chosen candidates:
  H10a: C6-gain at k = 50 with corrected singular values. Predicted sign with the target: positive.
  H10b: C8 with d_spec_norm, null at q = 1. Predicted sign with the target: positive.

Phase 2, on the 10 added datasets, seed-0 instance, same settings as Phase 1: build the rewired null for
each, compute both candidates once. Report for each: Spearman with the stored primary target, bootstrap
95% CI, Holm-adjusted p over the two tests. A hypothesis is supported if its Holm-adjusted p is below
0.05 and the sign is as predicted.
On the same 10 datasets, for comparison only: popularity Gini, popularity entropy, normalised RMSE_SC,
C6-gain uncorrected, and C8 with plain d_spec and d_spec_rel.
Then pooled over all 30: both candidates with the target, their partial correlations controlling for
Gini and for sparsity, and the correlation between the two candidates. The pooled analysis mixes
exploratory and confirmatory data and is labelled as such.
The alignment check runs first, and the per-dataset values are reported.

## Readout study amendment (2026-12-11, before any readout variant is computed on the 10 added datasets)
Phase 1 of the readout study (20 main datasets, exploratory) is committed (12d05db). Chosen variant for
Phase 2: R1mic (pooled recall: total removed interactions recovered in the per-user top L_u candidates /
total removed), relocation on (the paper's alpha = 0 perturbation), correction on (sigma~_j = ||M v_j||),
expressed as log(R1mic / R1mic of item popularity). Same code and settings as Phase 1 (k = 50 capped at
min(n, m) / 4, p = 0.1, 10 draws, np.random.seed(42), the library's perturbation code).
Predicted sign with the primary target: positive.
Test: one-sided Spearman (alternative: positive) between the variant and the stored primary target on the
10 added datasets (gowalla, foursquare_TKY, tmall-buy, retailrocket-view, ta-feng, mind, Amazon_Electronics,
KGRec-music, Amazon_Clothing_Shoes_and_Jewelry, Alibaba-iFashion); bootstrap 95% CI. Reported next to the
stored C6-gain (H10a) on the same 10 and the correction-off value of the variant.
