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
