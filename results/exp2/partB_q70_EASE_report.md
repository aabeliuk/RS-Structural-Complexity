EXPERIMENT 2, PART B: EASE, keep 70% per user; 20 datasets; RPA on test NDCG@10 (full = main-study run).

H6 (pre-specified): RPA(SC-Low) - RPA(Random) = +0.2107 [+0.1525, +0.2701]; supported: True; SC-Low better than Random on 19 of 20 datasets

| rule      |   n |   mean_RPA |   ci_lo |   ci_hi |   median_RPA |   beats_random_in |   beats_random_beyond_floor |   SC_low_minus_rule |   diff_ci_lo |   diff_ci_hi |   SC_low_better_in |
|:----------|----:|-----------:|--------:|--------:|-------------:|------------------:|----------------------------:|--------------------:|-------------:|-------------:|-------------------:|
| SC_low    |  20 |    -0.1136 | -0.1360 | -0.0916 |      -0.1054 |           19.0000 |                     18.0000 |            nan      |     nan      |     nan      |           nan      |
| SC_high   |  20 |    -0.4740 | -0.5444 | -0.3986 |      -0.5140 |            2.0000 |                      1.0000 |              0.3603 |       0.2718 |       0.4438 |            18.0000 |
| SVDho_low |  20 |    -0.1289 | -0.1606 | -0.0987 |      -0.1268 |           19.0000 |                     18.0000 |              0.0152 |       0.0006 |       0.0400 |            14.0000 |
| Sim       |  20 |    -0.1593 | -0.2277 | -0.0969 |      -0.1050 |           16.0000 |                     16.0000 |              0.0456 |      -0.0117 |       0.1134 |            11.0000 |
| pop_head  |  20 |    -0.0992 | -0.1277 | -0.0702 |      -0.0857 |           19.0000 |                     18.0000 |             -0.0145 |      -0.0337 |       0.0047 |             8.0000 |
| CE_low    |  20 |    -0.1118 | -0.1390 | -0.0826 |      -0.1125 |           19.0000 |                     18.0000 |             -0.0019 |      -0.0280 |       0.0225 |            10.0000 |
| Temporal  |  14 |    -0.1751 | -0.2597 | -0.0734 |      -0.2242 |           13.0000 |                     11.0000 |              0.0518 |      -0.0671 |       0.1534 |             9.0000 |
| Random    |  20 |    -0.3244 | -0.3717 | -0.2745 |      -0.3279 |          nan      |                    nan      |              0.2107 |       0.1525 |       0.2701 |            19.0000 |

Random noise floor: SD of RPA across the 3 seeds, per dataset: median 0.0123, mean 0.0183, max 0.0664 (RentTheRunway); "beats_random_beyond_floor" counts datasets where the rule exceeds Random by more than 2 x that SD.
