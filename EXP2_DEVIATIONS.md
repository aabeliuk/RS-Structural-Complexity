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
