# Experiment 7: rewiring on the 10 added datasets (EXP7_DESIGN.md, 05868de)

## Alignment and invariants (10 added)

Invariants asserted for every rewired file (per-user and per-item counts, no duplicates, no train/valid/test overlap, same row index, item popularity ranking); q = 1 identical to the Phase 2 null.
20 main: stored Exp 3 SC_rank at q = 0 vs exp5 stored SC_rank, max |diff| 1.1e-16.

| dataset                           |   sc_rank_q0_vs_stored |   sc_rmse_norm_q0_vs_instances |   d_spec_q0_vs_instances |   predictors_q1_vs_phase2_null | q1_equals_phase2_null   |
|:----------------------------------|-----------------------:|-------------------------------:|-------------------------:|-------------------------------:|:------------------------|
| gowalla                           |                0.0e+00 |                        0.0e+00 |                  0.0e+00 |                        0.0e+00 | True                    |
| foursquare_TKY                    |                0.0e+00 |                        0.0e+00 |                  0.0e+00 |                        0.0e+00 | True                    |
| tmall-buy                         |                0.0e+00 |                        0.0e+00 |                  0.0e+00 |                        0.0e+00 | True                    |
| retailrocket-view                 |                0.0e+00 |                        0.0e+00 |                  0.0e+00 |                        0.0e+00 | True                    |
| ta-feng                           |                0.0e+00 |                        0.0e+00 |                  0.0e+00 |                        0.0e+00 | True                    |
| mind                              |                0.0e+00 |                        0.0e+00 |                  0.0e+00 |                        0.0e+00 | True                    |
| Amazon_Electronics                |                0.0e+00 |                        2.2e-16 |                  0.0e+00 |                        0.0e+00 | True                    |
| KGRec-music                       |                4.7e-05 |                        0.0e+00 |                  0.0e+00 |                        0.0e+00 | True                    |
| Amazon_Clothing_Shoes_and_Jewelry |                0.0e+00 |                        0.0e+00 |                  0.0e+00 |                        0.0e+00 | True                    |
| Alibaba-iFashion                  |                0.0e+00 |                        0.0e+00 |                  2.8e-17 |                        0.0e+00 | True                    |

## Share of the original training interactions retained

| dataset                           |   0.0 |    0.1 |   0.25 |    0.5 |   0.75 |    1.0 |
|:----------------------------------|------:|-------:|-------:|-------:|-------:|-------:|
| Amazon_Books                      |     1 | 0.9    | 0.7501 | 0.5004 | 0.2511 | 0.0023 |
| Amazon_Grocery_and_Gourmet_Food   |     1 | 0.9    | 0.7501 | 0.5003 | 0.2508 | 0.002  |
| Amazon_Movies_and_TV              |     1 | 0.9    | 0.7501 | 0.5004 | 0.2509 | 0.0024 |
| BeerAdvocate                      |     1 | 0.9009 | 0.7556 | 0.5245 | 0.3162 | 0.1665 |
| Behance                           |     1 | 0.9001 | 0.7509 | 0.5038 | 0.2606 | 0.0255 |
| DianPing                          |     1 | 0.9    | 0.75   | 0.5002 | 0.2506 | 0.0014 |
| Food                              |     1 | 0.9001 | 0.7505 | 0.5024 | 0.2559 | 0.0156 |
| GoodReads                         |     1 | 0.9003 | 0.7521 | 0.5094 | 0.2748 | 0.0692 |
| RateBeer                          |     1 | 0.9011 | 0.758  | 0.5356 | 0.3453 | 0.2305 |
| RentTheRunway                     |     1 | 0.9    | 0.7502 | 0.5014 | 0.2529 | 0.0075 |
| Twitch-100k                       |     1 | 0.9    | 0.7502 | 0.5007 | 0.2521 | 0.0053 |
| anime                             |     1 | 0.9007 | 0.7554 | 0.5249 | 0.3159 | 0.1673 |
| book-crossing                     |     1 | 0.9001 | 0.751  | 0.5044 | 0.2619 | 0.0307 |
| lastfm                            |     1 | 0.9001 | 0.7518 | 0.5083 | 0.2717 | 0.0554 |
| ml-1m                             |     1 | 0.9013 | 0.7585 | 0.5383 | 0.352  | 0.2429 |
| netflix                           |     1 | 0.9013 | 0.7589 | 0.5413 | 0.3609 | 0.2573 |
| pinterest                         |     1 | 0.9    | 0.7502 | 0.5008 | 0.252  | 0.0043 |
| steam                             |     1 | 0.9002 | 0.7517 | 0.5073 | 0.2698 | 0.0503 |
| yahoo-music                       |     1 | 0.9009 | 0.7568 | 0.5298 | 0.3287 | 0.1945 |
| yelp2022                          |     1 | 0.9    | 0.7501 | 0.5005 | 0.2515 | 0.0036 |
| gowalla                           |     1 | 0.9    | 0.7502 | 0.5007 | 0.2523 | 0.0059 |
| foursquare_TKY                    |     1 | 0.9002 | 0.7516 | 0.5066 | 0.2683 | 0.0529 |
| tmall-buy                         |     1 | 0.9    | 0.7501 | 0.5006 | 0.2516 | 0.0044 |
| retailrocket-view                 |     1 | 0.9001 | 0.7504 | 0.5017 | 0.2546 | 0.0122 |
| ta-feng                           |     1 | 0.9001 | 0.7506 | 0.5028 | 0.2573 | 0.0181 |
| mind                              |     1 | 0.9002 | 0.751  | 0.5047 | 0.2621 | 0.0308 |
| Amazon_Electronics                |     1 | 0.9    | 0.7501 | 0.5003 | 0.2509 | 0.0023 |
| KGRec-music                       |     1 | 0.9002 | 0.7516 | 0.507  | 0.2684 | 0.0463 |
| Amazon_Clothing_Shoes_and_Jewelry |     1 | 0.9    | 0.75   | 0.5002 | 0.2505 | 0.0012 |
| Alibaba-iFashion                  |     1 | 0.9    | 0.7501 | 0.5002 | 0.2506 | 0.0015 |

EASE runs missing: 0

## H16 (confirmatory, 10 added): within-dataset Spearman(SC_rank, gain) over the six levels

Mean +0.977 [+0.960, +0.994] (bootstrap 95% CI, 2,000, seed 0); positive on 10/10; one-sided exact sign-flip p = 0.0009766 (2^10 assignments); undefined correlations set to 0: 0. H16 supported (criterion p < 0.05).

| dataset                           |   rho(SC_rank, gain) |
|:----------------------------------|---------------------:|
| gowalla                           |                1     |
| foursquare_TKY                    |                1     |
| tmall-buy                         |                1     |
| retailrocket-view                 |                1     |
| ta-feng                           |                0.943 |
| mind                              |                0.943 |
| Amazon_Electronics                |                0.943 |
| KGRec-music                       |                1     |
| Amazon_Clothing_Shoes_and_Jewelry |                0.943 |
| Alibaba-iFashion                  |                1     |

20 main (exploratory): +0.900 [+0.783, +0.980], positive on 20/20
30 pooled (exploratory): +0.926 [+0.846, +0.981], positive on 30/30

## Rewiring readout: every measure, 20 / 10 / 30

rho = mean within-dataset Spearman with the gain (6 levels) [bootstrap 95% CI over datasets]; expected = datasets with the expected sign / datasets with a defined correlation; shift = mean over datasets of (value(q = 1) - value(q = 0)) / SD, SD = between-dataset SD (ddof 1) of the q = 0 values over the datasets of the same column (20, 10 or 30).

| measure                                      | expected sign   | 20 main: rho            | 20 main: expected   |   20 main: shift | 10 added: rho           | 10 added: expected   |   10 added: shift | 30 pooled: rho          | 30 pooled: expected   |   30 pooled: shift |
|:---------------------------------------------|:----------------|:------------------------|:--------------------|-----------------:|:------------------------|:---------------------|------------------:|:------------------------|:----------------------|-------------------:|
| SC_rank (corrected, log ratio to popularity) | +               | +0.900 [+0.783, +0.980] | 20/20               |            -1.6  | +0.977 [+0.960, +0.994] | 10/10                |             -1.68 | +0.926 [+0.846, +0.981] | 30/30                 |              -1.61 |
| rank-based uncorrected (plain, log ratio)    | +               | +0.903 [+0.794, +0.980] | 20/20               |            -1.62 | +0.977 [+0.960, +0.994] | 10/10                |             -1.7  | +0.928 [+0.851, +0.981] | 30/30                 |              -1.64 |
| popularity recovery (R1mic of popularity)    | -               | -0.162 [-0.506, +0.204] | 11/20               |             0.04 | -0.180 [-0.528, +0.206] | 7/10                 |             -0    | -0.168 [-0.421, +0.088] | 18/30                 |               0.03 |
| raw RMSE_SC                                  | -               | -0.914 [-0.963, -0.851] | 20/20               |             0.56 | -0.977 [-0.994, -0.960] | 10/10                |              0.52 | -0.935 [-0.971, -0.890] | 30/30                 |               0.51 |
| in-sample SVD error (SVD RMSE)               | -               | -0.831 [-0.929, -0.709] | 19/20               |             0.33 | -0.949 [-0.994, -0.897] | 10/10                |              0.3  | -0.870 [-0.943, -0.779] | 29/30                 |               0.3  |
| normalised RMSE_SC                           | -               | -0.434 [-0.734, -0.086] | 15/20               |             0.03 | -0.189 [-0.594, +0.229] | 6/10                 |              0.04 | -0.352 [-0.602, -0.082] | 21/30                 |               0.03 |
| d_spec                                       | +               | +0.537 [+0.260, +0.771] | 17/20               |            -0.39 | +0.829 [+0.657, +0.949] | 10/10                |             -0.57 | +0.634 [+0.440, +0.810] | 27/30                 |              -0.43 |

Gain against q (does the gain fall with rewiring?), within-dataset Spearman(q, gain):
  20 main: -0.957 [-0.991, -0.903], negative on 20/20
  10 added: -0.983 [-1.000, -0.966], negative on 10/10
  30 pooled: -0.966 [-0.989, -0.928], negative on 30/30

## Per-dataset curves (10 added): SC_rank and EASE gain against q

SC_rank:

| dataset                           |    0.0 |    0.1 |   0.25 |    0.5 |   0.75 |    1.0 |
|:----------------------------------|-------:|-------:|-------:|-------:|-------:|-------:|
| gowalla                           |  1.622 |  1.428 |  0.983 |  0.089 | -0.794 | -0.899 |
| foursquare_TKY                    | -0.203 | -0.405 | -0.744 | -1.221 | -1.37  | -1.384 |
| tmall-buy                         | -0.448 | -0.668 | -1.096 | -1.963 | -2.753 | -3.13  |
| retailrocket-view                 |  1.135 |  0.798 |  0.391 | -0.346 | -0.617 | -0.77  |
| ta-feng                           |  0.299 |  0.071 | -0.384 | -0.891 | -1.191 | -1.163 |
| mind                              | -0.661 | -0.896 | -1.252 | -1.719 | -1.854 | -1.68  |
| Amazon_Electronics                | -0.361 | -0.484 | -1.028 | -1.485 | -1.773 | -1.779 |
| KGRec-music                       |  1.643 |  1.424 |  1.005 |  0.18  | -0.429 | -0.548 |
| Amazon_Clothing_Shoes_and_Jewelry | -1.248 | -1.454 | -1.893 | -2.3   | -2.437 | -2.231 |
| Alibaba-iFashion                  |  0.927 |  0.742 |  0.226 | -0.262 | -0.504 | -0.727 |

gain:

| dataset                           |    0.0 |    0.1 |   0.25 |    0.5 |   0.75 |    1.0 |
|:----------------------------------|-------:|-------:|-------:|-------:|-------:|-------:|
| gowalla                           |  1.677 |  1.548 |  1.345 |  0.692 | -0.466 | -0.847 |
| foursquare_TKY                    |  0.185 |  0.117 | -0.021 | -0.107 | -0.122 | -0.159 |
| tmall-buy                         |  0.127 |  0.088 |  0.043 | -0.043 | -0.108 | -0.109 |
| retailrocket-view                 |  3.145 |  3.006 |  2.758 |  1.987 |  0.043 | -1.255 |
| ta-feng                           |  0.439 |  0.315 |  0.086 | -0.319 | -0.59  | -0.612 |
| mind                              |  0.494 |  0.375 |  0.267 |  0.114 | -0.108 | -0.102 |
| Amazon_Electronics                |  0.072 | -0.035 | -0.132 | -0.444 | -0.657 | -0.598 |
| KGRec-music                       |  2.277 |  1.943 |  1.421 |  0.413 | -0.403 | -0.575 |
| Amazon_Clothing_Shoes_and_Jewelry | -0.212 | -0.257 | -0.313 | -0.39  | -0.436 | -0.434 |
| Alibaba-iFashion                  |  2.038 |  1.797 |  1.272 |  0.024 | -1.154 | -1.629 |

Curves for the 30 datasets: results/exp7/curves_30.csv

## Wall-clock (10 added)

| dataset                           |   rewire_seconds |   measurement_seconds |   EASE total s (5 runs) |   EASE max s |
|:----------------------------------|-----------------:|----------------------:|------------------------:|-------------:|
| gowalla                           |               71 |                  2182 |                    7867 |         1655 |
| foursquare_TKY                    |               17 |                   384 |                     169 |           39 |
| tmall-buy                         |              112 |                  3145 |                    5105 |         1255 |
| retailrocket-view                 |               53 |                  1281 |                    2828 |          584 |
| ta-feng                           |               76 |                  1382 |                    1238 |          289 |
| mind                              |               19 |                   470 |                     608 |          130 |
| Amazon_Electronics                |               74 |                  2936 |                    6530 |         1490 |
| KGRec-music                       |               87 |                   913 |                     325 |           69 |
| Amazon_Clothing_Shoes_and_Jewelry |               91 |                  3039 |                    5860 |         1213 |
| Alibaba-iFashion                  |               77 |                  1776 |                   10299 |         2112 |

Totals: rewiring 0.19 h, predictors + readout 4.86 h, EASE 11.34 h (sums of per-run wall-clock; EASE ran on two workers in parallel, rewiring on 2 processes).
