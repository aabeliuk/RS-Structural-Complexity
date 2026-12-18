# Experiment 6 extension to 30 datasets: report

Design: EXP6_DESIGN.md (556e988; amendment 1 f197f66; amendment 2 d071dcf/26bc5e3). Deviations: EXP6_DEVIATIONS.md.

Sections pending (written when Step 3 finishes): H3', H5', H6', H14, H15, noise table, RPA by rate, long tail, wall-clock.

## H12 (subsample check) on 20 / 10 / 30

### Pre-specified (15 models at 400k vs 9 at 100k), with the exploratory 9-vs-9 sensitivity of amendment 2

```
EXPERIMENT 6 EXTENSION, H12 on 20 / 10 / 30 (EXP6_DESIGN.md Step 4, amendment 2).
Checks: 100k gain recomputed vs stored (20 main) max |diff| 4.4e-16; 400k gain (15 models) recomputed vs stored (30) max |diff| 2.2e-16; 100k samples of the added: 30 instances, 9 models each.

|                                          | 20 main                              | 10 added                           | 30 pooled                           |
|:-----------------------------------------|:-------------------------------------|:-----------------------------------|:------------------------------------|
| direction: metric(400k) > metric(100k)   | 18/20, sign test p = 0.0002012       | 10/10, sign test p = 0.0009766     | 28/30, sign test p = 4.34e-07       |
| mean d_metric (finite)                   | +0.440 (infinite: 1)                 | +0.625 (infinite: 0)               | +0.504 (infinite: 1)                |
| Spearman 15-vs-9 (pre-specified)         | +0.683 [+0.27, +0.91], p = 0.000455  | -0.103 [-0.79, +0.81], p = 0.6115  | +0.376 [-0.06, +0.74], p = 0.02024  |
| Spearman 9-vs-9 (exploratory)            | +0.666 [+0.25, +0.89], p = 0.0006711 | -0.103 [-0.69, +0.66], p = 0.6115  | +0.397 [-0.04, +0.74], p = 0.015    |
| EASE selected at 400k (instances)        | 40/54                                | 19/24                              | 59/78                               |
| mean change in 400k gain, 15 -> 9 models | -0.1229 (changed on 16/20 datasets)  | -0.0974 (changed on 8/10 datasets) | -0.1144 (changed on 24/30 datasets) |

Per dataset:
| dataset                           |   metric_100k |   metric_400k |   gain_100k |   gain_400k_15 |   gain_400k_9 |   d_metric |   d_gain_15v9 |   d_gain_9v9 | group   | ease_selected_400k   |
|:----------------------------------|--------------:|--------------:|------------:|---------------:|--------------:|-----------:|--------------:|-------------:|:--------|:---------------------|
| Alibaba-iFashion                  |         0.373 |         0.903 |       1.017 |          2.131 |         1.768 |      0.53  |         1.114 |        0.751 | added   | 3/3                  |
| Amazon_Books                      |         0.206 |         1.019 |       0.807 |          1.905 |         1.758 |      0.813 |         1.098 |        0.951 | main    | 3/3                  |
| Amazon_Clothing_Shoes_and_Jewelry |        -2.252 |        -1.215 |      -0.01  |          0.006 |         0.008 |      1.037 |         0.016 |        0.018 | added   | 0/3                  |
| Amazon_Electronics                |        -1.153 |        -0.326 |       0.011 |          0.071 |         0.068 |      0.827 |         0.06  |        0.057 | added   | 3/3                  |
| Amazon_Grocery_and_Gourmet_Food   |        -0.503 |         0.673 |      -0.082 |          0.965 |         0.859 |      1.176 |         1.047 |        0.941 | main    | 3/3                  |
| Amazon_Movies_and_TV              |        -0.104 |         0.567 |       0.176 |          0.929 |         0.605 |      0.671 |         0.753 |        0.429 | main    | 3/3                  |
| BeerAdvocate                      |        -0.037 |         0.411 |       0.271 |          0.472 |         0.359 |      0.448 |         0.201 |        0.088 | main    | 3/3                  |
| Behance                           |         0.252 |         0.836 |       0.319 |          0.955 |         0.868 |      0.583 |         0.636 |        0.549 | main    | 3/3                  |
| DianPing                          |       inf     |         2.79  |       3.907 |          3.547 |         3.425 |   -inf     |        -0.36  |       -0.482 | main    | 3/3                  |
| Food                              |        -0.134 |         0.157 |      -0.033 |          0.153 |         0.124 |      0.292 |         0.186 |        0.157 | main    | 0/3                  |
| GoodReads                         |         0.38  |         0.679 |       0.523 |          1.157 |         1.017 |      0.299 |         0.635 |        0.494 | main    | 3/3                  |
| KGRec-music                       |         1.015 |         1.626 |       1.001 |          2.293 |         2.017 |      0.611 |         1.292 |        1.016 | added   | 3/3                  |
| RateBeer                          |         0.07  |         0.41  |       0.109 |          0.684 |         0.485 |      0.34  |         0.575 |        0.376 | main    | 3/3                  |
| RentTheRunway                     |        -0.398 |        -0.266 |       0.534 |          0.809 |         0.282 |      0.133 |         0.274 |       -0.253 | main    | 1/1                  |
| Twitch-100k                       |         1.175 |         1.414 |       1.205 |          1.413 |         1.413 |      0.239 |         0.209 |        0.209 | main    | 0/3                  |
| anime                             |         0.174 |         0.708 |       0.39  |          1.198 |         0.971 |      0.535 |         0.807 |        0.581 | main    | 3/3                  |
| book-crossing                     |        -0.03  |         0.291 |       0.004 |          1.349 |         1.145 |      0.322 |         1.345 |        1.141 | main    | 3/3                  |
| foursquare_TKY                    |        -0.553 |        -0.203 |       0.151 |          0.22  |         0.22  |      0.35  |         0.069 |        0.069 | added   | 0/1                  |
| gowalla                           |         1.274 |         1.657 |       1.534 |          1.684 |         1.728 |      0.383 |         0.15  |        0.194 | added   | 3/3                  |
| lastfm                            |         0.757 |         0.735 |       1.169 |          1.274 |         1.274 |     -0.022 |         0.105 |        0.105 | main    | 0/1                  |
| mind                              |        -1.098 |        -0.661 |       0.084 |          0.514 |         0.514 |      0.437 |         0.43  |        0.43  | added   | 0/1                  |
| ml-1m                             |         0.195 |         0.668 |      -0.027 |          0.279 |         0.215 |      0.473 |         0.306 |        0.241 | main    | 3/3                  |
| netflix                           |         0.135 |         0.527 |       0.24  |          0.666 |         0.556 |      0.392 |         0.426 |        0.315 | main    | 3/3                  |
| pinterest                         |         1.65  |         2.157 |       2.33  |          2.471 |         2.415 |      0.506 |         0.14  |        0.085 | main    | 3/3                  |
| retailrocket-view                 |         0.211 |         1.135 |       2.493 |          3.145 |         3.062 |      0.924 |         0.651 |        0.569 | added   | 1/1                  |
| steam                             |        -1.861 |        -1.768 |       0.11  |          0.07  |         0.067 |      0.093 |        -0.04  |       -0.043 | main    | 0/1                  |
| ta-feng                           |        -0.292 |         0.292 |       0.099 |          0.404 |         0.257 |      0.583 |         0.305 |        0.158 | added   | 3/3                  |
| tmall-buy                         |        -0.975 |        -0.409 |       0.012 |          0.119 |        -0.029 |      0.566 |         0.107 |       -0.041 | added   | 3/3                  |
| yahoo-music                       |         0.202 |         0.619 |       0.766 |          1.203 |         1.203 |      0.417 |         0.437 |        0.437 | main    | 0/3                  |
| yelp2022                          |         1.201 |         1.853 |       1.163 |          1.689 |         1.689 |      0.652 |         0.526 |        0.526 | main    | 0/3                  |

Selected 400k model counts (15 models): {'EASE': 59, 'SGL': 5, 'RecVAE': 5, 'MultiVAE': 2, 'ItemKNN': 2, 'SpectralCF': 2, 'MultiDAE': 1, 'LightGCN': 1, 'CDAE': 1}
```

### Exploratory additions (2026-12-18, requested after H12 was reported; not pre-specified; from stored values, exp6x_h12_explore.py)

```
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
```
