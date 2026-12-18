EXPLORATORY (not pre-specified), from stored values.

1. Direction of the gain

|                                        | 20 main   | 10 added   | 30 pooled   |
|:---------------------------------------|:----------|:-----------|:------------|
| gain(400k) > gain(100k), 9 vs 9        | 17/20     | 9/10       | 26/30       |
| gain(400k) > gain(100k), 15 vs 9       | 18/20     | 10/10      | 28/30       |
| same sign d_metric and d_gain, 9 vs 9  | 17/20     | 9/10       | 26/30       |
| same sign d_metric and d_gain, 15 vs 9 | 18/20     | 10/10      | 28/30       |

Datasets with a non-positive delta:
| dataset       | group   |   d_metric |   d_gain_15v9 |   d_gain_9v9 |
|:--------------|:--------|-----------:|--------------:|-------------:|
| DianPing      | main    |   -inf     |        -0.36  |       -0.482 |
| RentTheRunway | main    |      0.133 |         0.274 |       -0.253 |
| lastfm        | main    |     -0.022 |         0.105 |        0.105 |
| steam         | main    |      0.093 |        -0.04  |       -0.043 |
| tmall-buy     | added   |      0.566 |         0.107 |       -0.041 |

2. SC_rank vs gain on the same samples (9 models), Spearman [bootstrap 95% CI], one-sided p (greater)

|                           | 20 main                             | 10 added                            | 30 pooled                           |
|:--------------------------|:------------------------------------|:------------------------------------|:------------------------------------|
| 100k: n                   | 19                                  | 10                                  | 29                                  |
| 100k: rho                 | +0.767 [+0.40, +0.93], p = 6.43e-05 | +0.891 [+0.45, +1.00], p = 0.000271 | +0.796 [+0.57, +0.91], p = 1.21e-07 |
| 100k: excluded (infinite) | DianPing                            | none                                | DianPing                            |
| 400k: n                   | 20                                  | 10                                  | 30                                  |
| 400k: rho                 | +0.848 [+0.53, +0.97], p = 1.16e-06 | +0.770 [+0.25, +0.99], p = 0.00461  | +0.895 [+0.75, +0.96], p = 1.19e-11 |
| 400k: excluded (infinite) | none                                | none                                | none                                |
