# Experiment 9, deviations from EXP9_DESIGN.md (7bbf06f)

Each entry: time, what, why.

## 2026-12-31 00:00 -03: Step 1 check fails on one quantity; run stopped pending the study owner's decision
Evaluator check: on item-popularity scores the evaluator reproduces the stored most-popular values (validation and
test; NDCG@10, Recall@10, NDCG@20) on all 30 instances, max |difference| <= 1.0e-16.
PureSVD sanity (k = 50, test NDCG@10): lastfm 0.1649 (most-popular 0.0653, ItemKNN 0.2173, EASE 0.2281, best of 15
0.2336); ml-1m 0.0723 (most-popular 0.0626, ItemKNN 0.0713, EASE 0.0816 = best of 15). Validation picks k = 20 on both.
Recovery check (47 comparisons, results/exp9/step1_recovery_check.csv): 41 are exact (difference 0): (b), (c), (d) at
k = 50, (c) and (d) at full rank, relocation-off in-stream readouts. The 6 failures are all (b) uncorrected at full rank
(lastfm and ml-1m, draws 0-2): |difference| 2.1e-03 to 1.3e-02 > 1e-3.
Diagnosis: at full rank U S V' reproduces M^P to 1e-13 (checked), so every candidate cell (zero in M^P) scores zero up to
rounding and the ranking is decided by floating-point noise. Recomputing in float64 (as the stored sweep did) does not
reproduce the stored values either (differences 5e-04 to 5e-03): the quantity is not reproducible by construction.
The same holds for PureSVD (a) at full rank (U S V' = M). (c), (d) and (e) at full rank are well defined
(sigma~ - sigma carries signal) and reproduce exactly. Consequence for the design: with "largest k = full rank where
available", (a) and (b) at the largest k would rank on noise on the 13 datasets with min(n, m) <= 6000 (3 of the 10
Stage 2 datasets: foursquare_TKY, mind, KGRec-music), which would make H19 hold mechanically there.
Status: Stage 1 not started; decision requested from the study owner.
Decision (2026-12-31): Amendment 1 to EXP9_DESIGN.md (largest k = min(2000, min(n, m) - 1) for all methods; full rank
only for (c)-(e); Step 1 passes on the remaining 41 comparisons, all exact). Stage 1 started.

## 2026-12-31 00:07 -03: recovery at the amended largest k added before Stage 1 (implementation)
Amendment 1 moves the by-product to k = min(2000, min(n, m) - 1), but exp9.py computed the hidden-interaction recovery
only at k = 50 and at the top decomposed rank (full rank on the 13 dense datasets). Stage 1, started at 00:07, was stopped
within minutes (no output written), the recovery is now also computed at the amended largest k, and Stage 1 was
restarted. The Step 1 files of lastfm and ml-1m (variants off/on) were moved to results/exp9/step1_runs/ (the Step 1
check reads them there) and both are re-run with the rest of Stage 1; their PureSVD files are unaffected and kept.

## 2026-12-31 00:10 -03: amendment 2 (study owner); stored full-rank uncorrected values are rounding noise
- Stage 1 (restarted at about 00:08 under amendment 1) was stopped again at about 00:09 before any output, for amendment 2
  (EXP9_DESIGN.md): k_max = largest grid value below min(n, m) for all methods; (a), (b) not computed at full rank;
  full rank for (c)-(e) descriptive only; tie safeguard (> 1% tied users -> undefined). exp9.py changed accordingly;
  the Step 1 PureSVD files of lastfm and ml-1m (which include (a) at full rank and the capped grid value 1,858) were
  moved to results/exp9/step1_runs/; both datasets are re-run in Stage 1.
- The six Step 1 failures are expected, not code failures: the stored values for the uncorrected reconstruction at
  full rank in results/exp4/csweep_values.csv (rec_hat, SC_rank_hat and overlap at k = "full") and the corresponding
  per-draw rows of results/exp4/csweep/<ds>.json (rec_plain, overlap at k = "full") are rounding noise and must not be
  used. (The same applies to "plain" at k = "full" in results/exp4/ksweep/ and ksweep2/.) The 41 other checks stand.

## 2026-12-31 00:13 -03: amendment 2, point 3 holds for relocation off only (fact found on the first Stage 1 dataset)
At full rank U S V' = M^P. Without relocation M^P is zero on every candidate, so (c) corrected and (d) correction-only
rank the candidates identically (lastfm: 0.17935 and 0.17935, test NDCG@10). With relocation on, M^P = 1 on the
relocated cells, which are empty in M and therefore candidates, so (c) = (d) + 1 there and the relocated (random) cells
are pushed to the top (lastfm: (c) 0.03595, (d) 0.21544). The full-rank table therefore shows (c) = (d) as one row for
relocation off and as separate rows for relocation on, with this explanation. For the same reason (a) is undefined at
full rank in both settings, while (b) with relocation on would rank the relocated cells first rather than tie all
candidates; (b) is not computed at full rank either way (amendment 2, point 2). No result is changed.

## 2026-12-31 01:10 -03: timestamps corrected
The times in the four entries above were first written as estimates and were wrong; they are corrected from the commit
and file times (Step 1 commit 00:00; amendment 1 00:07; amendment 2 00:10; lastfm run 00:10-00:11 under amendment 2;
the other 19 Stage 1 datasets started at about 00:12). No content changed.

## 2027-01-01 01:30 -03: completion, cost, report fix
- Stage 1 (20 main, both variants): 2026-12-31 00:12 to 17:20 (17.1 h wall-clock, 3 processes, 2 BLAS threads each;
  machine load from other users' jobs 5-22). Stage 2 (10 added, frozen variant): 19:41 to 01:17 (5.6 h). Total about
  22.7 h wall-clock, in line with the design estimate (22 h); runs were slower than estimated per decomposition while the
  load was high and faster after it fell. No run failed; no undefined cell (tie safeguard) anywhere.
- Report fix (no result changed): the per-dataset tables printed "best | k_max" inside a Markdown cell, which shifted the
  columns; the separator is now "/". stage1_report.md was regenerated with the fix after commit 42d5b1a.
- Run-time comparison with EASE: the stored EASE times come from the main study (different machine load; some EASE
  runs used the GPU path of EXP3_DEVIATIONS 2026-12-09); the comparison is indicative only.
