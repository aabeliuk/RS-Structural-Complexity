# Experiment 1, deviations from EXP1_DESIGN.md

Each entry: time, what deviates, why.


## 2026-12-05 21:12 -03: timing-run instances after the dataset amendment
What: the Step 2 timing run started (16:3x) on the smallest, median and largest catalog of the
original 27 datasets: lastfm__b400k_s0 (2,823 items), GoodReads__b400k_s1 (23,392),
DianPing__b400k_s1 (34,877). After the amendment of 2026-12-05 (seven added datasets) the smallest
catalog is mind__b400k_s0 (2,704 items) and the largest gowalla__b400k_s0 (36,810); the median is
unchanged. The timing run is extended with mind__b400k_s0 and gowalla__b400k_s0, same 22 models,
same 45-minute limit; the drop rule applies over all five instances (a model is dropped if it fails
or exceeds 45 minutes on any of them). The three original instances are kept, not replaced.
Why: the additions arrived while the timing run was in progress; replacing finished timings would
discard information, and applying the rule to all five is the stricter reading. Decided before any
timing result on the two new instances and before any correlation with performance.
