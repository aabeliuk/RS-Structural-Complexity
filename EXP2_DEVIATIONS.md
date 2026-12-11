# Experiment 2, deviations from EXP2_DESIGN.md

Each entry: time, what deviates, why.


## 2026-12-07 21:20 -03: Part A scoring crash and fix (implementation, not a design change)
What: the first Part A scoring run (started 12:47) stopped at 19:3x after 70 of 100 jobs. The six
main datasets without timestamps (GoodReads, anime, book-crossing, lastfm, pinterest, yahoo-music)
failed because exp2_scores.py selected a timestamp column for the score input; the error in one
job ended the whole process pool. The 70 completed jobs (14 datasets x 5 conditions) were complete
and are kept.
Fix (19:40): the score input is (user_id, item_id) plus timestamp where the data has one; no score
uses timestamps (Temporal is a Part B rule only). The 30 missing jobs were rerun with the same seeds;
nothing else changed. No Part A result had been computed or looked at before the fix.

## 2026-12-08 23:00 -03: execution order and an addition to Part B (declared before any Part B result)
(a) Execution order changed: Part B (selection on clean data) runs before the Part A denoising-utility
    runs. GPUs: LightGCN Part B at 50% first, then the Part A utility conditions. CPU: EASE Part B at
    50% (all rules) first; then 70% and 90%; then the addition (b); then the Part A utility runs.
    H6 is reported as soon as EASE at 50% is complete. No analysis choice changes.
(b) Addition: keep rates 10% and 30% for the four strategies of the paper's Figure 2 (SC-Low,
    SC-High, Random with 3 seeds, Temporal), EASE only, reported as secondary. H6 stays at 50% as
    designed. Declared before any Part B training had started.

## 2026-12-08 22:50 -03: removal rule inverted in the dry run (caught before any training)
What: in the first version of exp2_train.py the Part A removal rule kept the highest-scored
interactions instead of removing them. A dry run of the conditions (no training) on ml-1m showed SC
removal taking out 4.3% of the injected interactions against 19.9% for random removal; the sign was
corrected (SC removal then removes 49.0%). No training had been run with the inverted rule.

## 2026-12-08 22:55 -03: failed first launch (no result produced)
What: the first launch of the Experiment 2 workers failed on every run within a second: the
training code's leakage guard compares row indices, and the condition files had been re-indexed, so
validation/test indices collided with training indices. 98 runs were recorded as failed without any
training; they were deleted and the original row ids were restored in every condition file.
Statement: no result was produced or seen before either fix.

## 2026-12-09 (decision of the study owner): EASE on GPU and order of the remaining EASE runs
What: after a check that EASE on GPU and on CPU agree within 1e-3 on one instance, the remaining
EASE runs also use the free GPUs, and the Part A utility conditions run before the 90%, 10% and 30%
rates (order: 70% as already running, Part A, 90%, 10%, 30%).
Check result (2026-12-09): Behance, B_SC_low_q50, EASE re-run on GPU 0 with the same code and settings:
37 stored metrics compared, maximum |GPU - CPU| = 0 (within 1e-3). EASE then also runs on the GPUs.

## 2026-12-09 12:00 -03: execution-order change (CPU budget), decision of the study owner
What: the CPU was oversubscribed (load average about 40 on 8 cores). Priority set to: (1) Experiment 3
predictors, (2) Experiment 4 Phase 1, (3) Experiment 3 fits, (4) Experiment 2 EASE, Part A utility
runs (H5) first, then 70%. The Experiment 2 EASE runs at 90%, 10% and 30% are paused until (1)-(3)
are done (they enter the queue only when results/exp2/RELEASE_RATES exists). At most as many
CPU-bound jobs as cores run at once. The Experiment 2 CPU worker was stopped; its run in progress
(Amazon_Books, B_Random_s2_q70, no result written) was released and will be rerun from scratch.
No analysis choice changes.

## 2026-12-09 12:30 -03: EASE computation on the GPU for catalogs up to 25,000 items (implementation)
RecBole's EASE computes on the CPU whatever the device (the earlier "GPU vs CPU" check of 2026-12-09
compared two CPU computations, hence its zero difference). ease_gpu.py computes the same quantities on
the GPU in float32 (G = X^T X + reg I, inverse via Cholesky, B = P / -diag(P), zero diagonal, scores
X[user] @ B) for catalogs of at most 25,000 items; larger catalogs keep RecBole's CPU path. Check on
GoodReads, B_SC_low_q50 (24,847 items): 37 stored metrics, max |GPU - CPU| = 4.0e-04 (valid_hit@10),
within 1e-3; test NDCG@10 0.209 in both; 37 s vs 166 s. Used for EASE runs started after this entry;
runs before it used the CPU path.

## 2026-12-10: the 90%, 10% and 30% EASE runs released (study owner)
Experiment 3 predictors, Experiment 4 Phase 1 and the Experiment 3 fits are done. The paused EASE runs
enter the queue after the remaining 70% runs, on the GPU workers at reduced priority (nice 10).

## 2026-12-11: four runs re-run after a GPU memory collision (infrastructure)
GoodReads B_Random_s0/s1/s2_q30 and B_SC_high_q30 (EASE) failed with CUDA out of memory: the GPU was
shared at the time with an exploratory Experiment 4 job computing EASE inverses on the same device. The
four runs were re-run alone with identical settings (same code, seeds, files, reg_weight) after all other
jobs had finished. No other run failed.
