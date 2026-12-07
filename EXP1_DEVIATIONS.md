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

## 2026-12-05 21:40 -03: five-instance timing rule withdrawn
The entry above (21:12) proposed extending the timing run to mind__b400k_s0 and gowalla__b400k_s0
and applying the drop rule over five instances. That proposal is withdrawn (decision of the study
owner, 2026-12-05). The model set is decided on the three original timing instances only
(lastfm__b400k_s0, GoodReads__b400k_s1, DianPing__b400k_s1), as the amendment states: the
additions use the set of models that survived the timing run of the main study. The extension was
stopped; the mind/gowalla timings already run (gowalla: ItemKNN, FISM, BPR, DMF, ENMF, CDAE, NNCF;
mind: none) are kept as information only and play no role in any decision.

## 2026-12-05 21:50 -03: Step 2 result (record, not a deviation)
Dropped on the three original timing instances: ConvNCF, NNCF (GPU out of memory on all three),
FISM (out of memory on GoodReads), MacridVAE (out of memory on DianPing; 7.19 GB allocated by the
process itself, not contention), GCMC (over 45 min on DianPing), DGCF (over 45 min on GoodReads and
DianPing). 16 models survive; every family is represented. Projected main run 26.2 h on 2 GPUs
(over the 24 h threshold): stopped and reported, main run not started.

## 2026-12-07 09:30 -03: arm 1 starts before the Step 4 report
What: the plan runs robustness arm 1 (Step 5) after the Step 4 report. The run queue continues
from the additions into arm 1 without waiting; the Step 4 analysis on the 20 main datasets is done
in parallel. Main run finished 2026-12-07 05:01 (54/54 instances).
Why: keeps the GPUs busy (decision of the study owner, 2026-12-07). Arm 1 results play no part in
the primary analysis; they are not read until the Step 4 report is sent.
