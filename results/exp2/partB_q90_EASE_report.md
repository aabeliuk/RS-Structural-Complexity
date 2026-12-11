EXPERIMENT 2, PART B: EASE, keep 90% per user; 20 datasets; RPA on test NDCG@10 (full = main-study run).

H6 (pre-specified): RPA(SC-Low) - RPA(Random) = +0.0954 [+0.0617, +0.1323]; supported: True; SC-Low better than Random on 20 of 20 datasets

| rule      |   n |   mean_RPA |   ci_lo |   ci_hi |   median_RPA |   beats_random_in |   beats_random_beyond_floor |   SC_low_minus_rule |   diff_ci_lo |   diff_ci_hi |   SC_low_better_in |
|:----------|----:|-----------:|--------:|--------:|-------------:|------------------:|----------------------------:|--------------------:|-------------:|-------------:|-------------------:|
| SC_low    |  20 |    -0.0341 | -0.0415 | -0.0267 |      -0.0350 |           20.0000 |                     16.0000 |            nan      |     nan      |     nan      |           nan      |
| SC_high   |  20 |    -0.2502 | -0.3219 | -0.1816 |      -0.2293 |            3.0000 |                      2.0000 |              0.2161 |       0.1454 |       0.2883 |            18.0000 |
| SVDho_low |  20 |    -0.0412 | -0.0482 | -0.0343 |      -0.0439 |           19.0000 |                     15.0000 |              0.0071 |       0.0030 |       0.0127 |            14.0000 |
| Sim       |  20 |    -0.0383 | -0.0646 | -0.0174 |      -0.0248 |           18.0000 |                     15.0000 |              0.0042 |      -0.0180 |       0.0309 |             7.0000 |
| pop_head  |  20 |    -0.0267 | -0.0384 | -0.0168 |      -0.0215 |           19.0000 |                     15.0000 |             -0.0074 |      -0.0157 |       0.0016 |             6.0000 |
| CE_low    |  20 |    -0.0255 | -0.0365 | -0.0151 |      -0.0250 |           19.0000 |                     18.0000 |             -0.0086 |      -0.0185 |       0.0022 |             5.0000 |
| Temporal  |  14 |    -0.0847 | -0.1383 | -0.0339 |      -0.0389 |           11.0000 |                     10.0000 |              0.0477 |      -0.0061 |       0.1041 |             7.0000 |
| Random    |  20 |    -0.1295 | -0.1643 | -0.0959 |      -0.1046 |          nan      |                    nan      |              0.0954 |       0.0617 |       0.1323 |            20.0000 |

Random noise floor: SD of RPA across the 3 seeds, per dataset: median 0.0081, mean 0.0150, max 0.1269 (RentTheRunway); "beats_random_beyond_floor" counts datasets where the rule exceeds Random by more than 2 x that SD.
