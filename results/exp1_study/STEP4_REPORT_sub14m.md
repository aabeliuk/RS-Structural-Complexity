# Experiment 1 study, Step 4 report (27 datasets)

Pre-specified design: EXP1_DESIGN.md; deviations: EXP1_DEVIATIONS.md. Arm 1 results are not used.

## 1. Exclusions and final datasets

| dataset                         |   raw_rows_dedup |   core_rows |   core_users |   core_items |   rows |   users |   items | reason          |
|:--------------------------------|-----------------:|------------:|-------------:|-------------:|-------:|--------:|--------:|:----------------|
| Amazon_Digital_Music            |           128763 |           0 |            0 |            0 |      0 |       0 |       0 | 5-core empty    |
| Amazon_Health_and_Personal_Care |           488188 |           0 |            0 |            0 |      0 |       0 |       0 | 5-core empty    |
| KDD2010-algebra2006_2007        |            41116 |       40349 |         1525 |          151 |  40349 |    1525 |     151 | 151 items < 500 |
| ModCloth                        |            82340 |       15798 |         2238 |          301 |  15798 |    2238 |     301 | 301 items < 500 |
| douban                          |          1932952 |      967682 |       108663 |           28 | 400009 |   44779 |      28 | 28 items < 500  |
| epinions                        |           188128 |           0 |            0 |            0 |      0 |       0 |       0 | 5-core empty    |
| jester                          |          4136360 |     4136360 |        73421 |          100 | 400090 |    7072 |     100 | 100 items < 500 |

Final: 14 datasets, 30 instances (6 used in full, 1 seed; 8 with 3 seeds): BeerAdvocate, Behance, Food, KGRec-music, RentTheRunway, book-crossing, foursquare_TKY, lastfm, mind, ml-1m, pinterest, retailrocket-view, steam, ta-feng.

## 2. Models

Best-of set (14 models that complete on every instance):

| family        | model                               |
|:--------------|:------------------------------------|
| neighbourhood | ItemKNN                             |
| latent factor | BPR, DMF                            |
| neural        | NeuMF, CDAE, EASE                   |
| graph         | SpectralCF, NGCF, LightGCN, SimpleX |
| VAE           | MultiDAE, MultiVAE, RecVAE          |
| other         | NCEPLRec                            |

Dropped at the timing run (three original instances): ConvNCF, NNCF (GPU out of memory on all three), FISM (out of memory, GoodReads), MacridVAE (out of memory, DianPing), GCMC (over 45 min, DianPing), DGCF (over 45 min, GoodReads and DianPing).

Failed in the full run: ENMF on 3 instances (book-crossing__b400k_s0, book-crossing__b400k_s1, book-crossing__b400k_s2), GPU out of memory; excluded from best-of.

Failed in the full run: SGL on 0 instances (), GPU out of memory; excluded from best-of.

Best-of model chosen per instance: {'EASE': 23, 'MultiVAE': 2, 'RecVAE': 2, 'MultiDAE': 1, 'SpectralCF': 1, 'LightGCN': 1}. Families covered by the best-of set: all six. No ties at the top of validation NDCG@10.

## 3. Per dataset (sorted by the primary target)

| dataset           | best model (per seed)        |   best NDCG@10 |   most-popular NDCG@10 |   random NDCG@10 |   target log(best/MP) |   RMSE_SC norm |   d_spec |   seeds |
|:------------------|:-----------------------------|---------------:|-----------------------:|-----------------:|----------------------:|---------------:|---------:|--------:|
| retailrocket-view | EASE                         |        0.1265  |               0.005451 |        0.0002709 |               3.145   |          1.09  |   0.2423 |       1 |
| pinterest         | EASE, EASE, EASE             |        0.05883 |               0.004984 |        0.0006272 |               2.471   |          1.024 |   1.325  |       3 |
| KGRec-music       | EASE, EASE, EASE             |        0.3642  |               0.03677  |        0.001749  |               2.293   |          1.062 |   2.13   |       3 |
| book-crossing     | EASE, EASE, EASE             |        0.0554  |               0.01441  |        0.0002438 |               1.349   |          1.109 |   0.4444 |       3 |
| lastfm            | RecVAE                       |        0.2344  |               0.06533  |        0.002373  |               1.278   |          1.2   |   0.5861 |       1 |
| Behance           | EASE, EASE, EASE             |        0.0194  |               0.007468 |        0.0003057 |               0.9549  |          1.07  |   0.8165 |       3 |
| RentTheRunway     | EASE                         |        0.0083  |               0.003698 |        0.001465  |               0.8085  |          1.107 |   0.1146 |       1 |
| mind              | RecVAE                       |        0.0248  |               0.01483  |        0.001728  |               0.5141  |          1.21  |   1.096  |       1 |
| BeerAdvocate      | EASE, EASE, EASE             |        0.0417  |               0.02601  |        0.001163  |               0.4719  |          1.177 |   1.852  |       3 |
| ta-feng           | EASE, EASE, EASE             |        0.06297 |               0.04206  |        0.000472  |               0.4035  |          1.065 |   1.021  |       3 |
| ml-1m             | EASE, EASE, EASE             |        0.08207 |               0.06207  |        0.006174  |               0.2793  |          1.166 |   2.438  |       3 |
| foursquare_TKY    | LightGCN                     |        0.1903  |               0.1493   |        0.001102  |               0.2425  |          1.141 |   0.4437 |       1 |
| Food              | MultiVAE, MultiDAE, MultiVAE |        0.0154  |               0.01321  |        0.0001995 |               0.153   |          1.085 |   0.2946 |       3 |
| steam             | SpectralCF                   |        0.0638  |               0.0595   |        0.001186  |               0.06986 |          1.187 |   1.446  |       1 |

NDCG values are means over seeds; the target is the mean over seeds of the log ratio. Model metrics are stored by RecBole with 4 decimals; the references are exact.

## 4. Primary tests (H1, H2)

| hypothesis   | predictor                   | predicted_sign   |   n |    rho |   ci_lo |   ci_hi |     p |   p_holm | supported   |   partial_rho |   partial_ci_lo |   partial_ci_hi |   partial_p | adds_value   |
|:-------------|:----------------------------|:-----------------|----:|-------:|--------:|--------:|------:|---------:|:------------|--------------:|----------------:|----------------:|------------:|:-------------|
| H1           | RMSE_SC normalised (binary) | -                |  14 | -0.389 |  -0.794 |   0.186 | 0.169 |    0.338 | False       |        -0.385 |          -0.839 |           0.448 |       0.216 | False        |
| H2           | d_spec (binary)             | +                |  14 | -0.121 |  -0.686 |   0.494 | 0.681 |    0.681 | False       |        -0.004 |          -0.647 |           0.661 |       0.99  | False        |

Spearman across datasets, bootstrap 95% percentile CI over datasets (2,000 resamples), Holm over the two two-sided p. Partial: Spearman controlling for sparsity and mean interactions per user; "adds_value" = partial CI excludes 0 in the predicted direction.

## 5. Full correlation table (primary target)

| variable                        | kind     |   n |    rho |   ci_lo |   ci_hi |     p |
|:--------------------------------|:---------|----:|-------:|--------:|--------:|------:|
| RMSE_SC normalised (binary)     | ours     |  14 | -0.389 |  -0.794 |   0.186 | 0.169 |
| d_spec (binary)                 | ours     |  14 | -0.121 |  -0.686 |   0.494 | 0.681 |
| RMSE_SC raw (binary)            | ours     |  14 | -0.121 |  -0.639 |   0.44  | 0.681 |
| RMSE_SC normalised (ratings)    | ours     |   4 |  0.8   |  -1     |   1     | 0.2   |
| d_spec (ratings)                | ours     |   4 |  0.4   |  -1     |   1     | 0.6   |
| sparsity                        | baseline |  14 |  0.165 |  -0.489 |   0.746 | 0.573 |
| effective rank                  | baseline |  14 |  0.055 |  -0.494 |   0.608 | 0.852 |
| SVD RMSE                        | baseline |  14 |  0.187 |  -0.422 |   0.707 | 0.523 |
| mean interactions per user      | baseline |  14 | -0.13  |  -0.59  |   0.456 | 0.659 |
| popularity Gini                 | baseline |  14 | -0.499 |  -0.853 |   0.079 | 0.069 |
| popularity entropy (normalised) | baseline |  14 |  0.534 |  -0.087 |   0.871 | 0.049 |
| n_items                         | baseline |  14 |  0.121 |  -0.43  |   0.603 | 0.681 |
| n_users                         | baseline |  14 |  0.086 |  -0.549 |   0.742 | 0.771 |

## 6. Secondary analyses (exploratory)

| target                                                           | hypothesis          | predictor                    |   n |    rho |   ci_lo |   ci_hi |     p | ci_excludes_0_predicted   |   partial_rho |   partial_ci_lo |   partial_ci_hi |
|:-----------------------------------------------------------------|:--------------------|:-----------------------------|----:|-------:|--------:|--------:|------:|:--------------------------|--------------:|----------------:|----------------:|
| log(best/most-popular) P@10                                      | H1                  | RMSE_SC normalised (binary)  |  14 | -0.385 |  -0.795 |   0.177 | 0.175 | False                     |        -0.41  |          -0.856 |           0.436 |
| log(best/most-popular) P@10                                      | H2                  | d_spec (binary)              |  14 | -0.174 |  -0.736 |   0.478 | 0.553 | False                     |        -0.058 |          -0.676 |           0.581 |
| log(best/most-popular) RECALL@10                                 | H1                  | RMSE_SC normalised (binary)  |  14 | -0.468 |  -0.835 |   0.089 | 0.091 | False                     |        -0.443 |          -0.853 |           0.331 |
| log(best/most-popular) RECALL@10                                 | H2                  | d_spec (binary)              |  14 | -0.09  |  -0.652 |   0.508 | 0.759 | False                     |         0.009 |          -0.66  |           0.673 |
| log(best/most-popular) MRR@10                                    | H1                  | RMSE_SC normalised (binary)  |  14 | -0.358 |  -0.784 |   0.226 | 0.208 | False                     |        -0.361 |          -0.836 |           0.468 |
| log(best/most-popular) MRR@10                                    | H2                  | d_spec (binary)              |  14 | -0.095 |  -0.658 |   0.511 | 0.748 | False                     |        -0.008 |          -0.648 |           0.648 |
| log(best/most-popular) P@20                                      | H1                  | RMSE_SC normalised (binary)  |  14 | -0.367 |  -0.831 |   0.205 | 0.197 | False                     |        -0.369 |          -0.884 |           0.459 |
| log(best/most-popular) P@20                                      | H2                  | d_spec (binary)              |  14 | -0.204 |  -0.762 |   0.446 | 0.483 | False                     |        -0.153 |          -0.73  |           0.468 |
| log(best/most-popular) RECALL@20                                 | H1                  | RMSE_SC normalised (binary)  |  14 | -0.451 |  -0.848 |   0.126 | 0.106 | False                     |        -0.434 |          -0.866 |           0.279 |
| log(best/most-popular) RECALL@20                                 | H2                  | d_spec (binary)              |  14 | -0.02  |  -0.613 |   0.544 | 0.946 | False                     |         0.004 |          -0.645 |           0.641 |
| log(best/most-popular) NDCG@20                                   | H1                  | RMSE_SC normalised (binary)  |  14 | -0.402 |  -0.801 |   0.163 | 0.154 | False                     |        -0.389 |          -0.836 |           0.423 |
| log(best/most-popular) NDCG@20                                   | H2                  | d_spec (binary)              |  14 | -0.108 |  -0.672 |   0.501 | 0.714 | False                     |        -0.001 |          -0.639 |           0.648 |
| log(best/most-popular) MRR@20                                    | H1                  | RMSE_SC normalised (binary)  |  14 | -0.358 |  -0.784 |   0.226 | 0.208 | False                     |        -0.361 |          -0.836 |           0.468 |
| log(best/most-popular) MRR@20                                    | H2                  | d_spec (binary)              |  14 | -0.095 |  -0.658 |   0.511 | 0.748 | False                     |        -0.008 |          -0.648 |           0.648 |
| log(best/random) NDCG@10                                         | H1                  | RMSE_SC normalised (binary)  |  14 | -0.393 |  -0.721 |   0.065 | 0.164 | False                     |        -0.209 |          -0.685 |           0.524 |
| log(best/random) NDCG@10                                         | H2                  | d_spec (binary)              |  14 | -0.257 |  -0.88  |   0.427 | 0.375 | False                     |        -0.136 |          -0.795 |           0.671 |
| log(most-popular/random) NDCG@10                                 | H1                  | RMSE_SC normalised (binary)  |  14 |  0.02  |  -0.587 |   0.551 | 0.946 | False                     |         0.327 |          -0.502 |           0.832 |
| log(most-popular/random) NDCG@10                                 | H2                  | d_spec (binary)              |  14 | -0.178 |  -0.764 |   0.432 | 0.543 | False                     |        -0.173 |          -0.802 |           0.592 |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H1                  | RMSE_SC normalised (binary)  |  14 | -0.451 |  -0.884 |   0.208 | 0.106 | False                     |        -0.418 |          -0.888 |           0.41  |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H2                  | d_spec (binary)              |  14 | -0.081 |  -0.612 |   0.479 | 0.782 | False                     |        -0.085 |          -0.682 |           0.603 |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H1                  | RMSE_SC normalised (binary)  |  14 | -0.389 |  -0.794 |   0.186 | 0.169 | False                     |        -0.385 |          -0.839 |           0.448 |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H2                  | d_spec (binary)              |  14 | -0.121 |  -0.686 |   0.494 | 0.681 | False                     |        -0.004 |          -0.647 |           0.661 |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |  14 | -0.345 |  -0.745 |   0.247 | 0.227 | False                     |        -0.343 |          -0.804 |           0.401 |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |  14 |  0.112 |  -0.58  |   0.713 | 0.703 | False                     |         0.164 |          -0.525 |           0.769 |
| best of family latent factor: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |  14 | -0.332 |  -0.837 |   0.268 | 0.246 | False                     |        -0.359 |          -0.86  |           0.429 |
| best of family latent factor: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |  14 | -0.002 |  -0.569 |   0.591 | 0.994 | False                     |        -0.039 |          -0.602 |           0.576 |
| best of family neural: log(model/most-popular) NDCG@10           | H1                  | RMSE_SC normalised (binary)  |  14 | -0.389 |  -0.794 |   0.186 | 0.169 | False                     |        -0.385 |          -0.839 |           0.448 |
| best of family neural: log(model/most-popular) NDCG@10           | H2                  | d_spec (binary)              |  14 | -0.121 |  -0.686 |   0.494 | 0.681 | False                     |        -0.004 |          -0.647 |           0.661 |
| best of family graph: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |  14 | -0.275 |  -0.737 |   0.335 | 0.342 | False                     |        -0.287 |          -0.794 |           0.552 |
| best of family graph: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |  14 | -0.011 |  -0.608 |   0.593 | 0.97  | False                     |        -0.003 |          -0.603 |           0.659 |
| best of family VAE: log(model/most-popular) NDCG@10              | H1                  | RMSE_SC normalised (binary)  |  14 | -0.257 |  -0.732 |   0.377 | 0.375 | False                     |        -0.26  |          -0.79  |           0.621 |
| best of family VAE: log(model/most-popular) NDCG@10              | H2                  | d_spec (binary)              |  14 | -0.09  |  -0.648 |   0.519 | 0.759 | False                     |        -0.071 |          -0.637 |           0.592 |
| best of family other: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |  14 | -0.495 |  -0.847 |   0.063 | 0.072 | False                     |        -0.444 |          -0.851 |           0.35  |
| best of family other: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |  14 | -0.095 |  -0.636 |   0.483 | 0.748 | False                     |         0.018 |          -0.678 |           0.71  |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC raw (binary)         |  14 | -0.121 |  -0.639 |   0.44  | 0.681 | False                     |        -0.597 |          -0.908 |           0.275 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC normalised (ratings) |   4 |  0.8   |  -1     |   1     | 0.2   | False                     |         1     |          -1     |           1     |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | d_spec (ratings)             |   4 |  0.4   |  -1     |   1     | 0.6   | False                     |         1     |          -1     |           1     |

|rho| differences, ours minus baseline (primary target, paired bootstrap):

| ours                        | baseline                        |   n |   abs_rho_ours |   abs_rho_baseline |   diff |   ci_lo |   ci_hi |
|:----------------------------|:--------------------------------|----:|---------------:|-------------------:|-------:|--------:|--------:|
| RMSE_SC normalised (binary) | sparsity                        |  14 |          0.389 |              0.165 |  0.224 |  -0.436 |   0.644 |
| RMSE_SC normalised (binary) | effective rank                  |  14 |          0.389 |              0.055 |  0.334 |  -0.342 |   0.641 |
| RMSE_SC normalised (binary) | SVD RMSE                        |  14 |          0.389 |              0.187 |  0.202 |  -0.264 |   0.56  |
| RMSE_SC normalised (binary) | mean interactions per user      |  14 |          0.389 |              0.13  |  0.259 |  -0.402 |   0.68  |
| RMSE_SC normalised (binary) | popularity Gini                 |  14 |          0.389 |              0.499 | -0.11  |  -0.556 |   0.375 |
| RMSE_SC normalised (binary) | popularity entropy (normalised) |  14 |          0.389 |              0.534 | -0.145 |  -0.482 |   0.274 |
| RMSE_SC normalised (binary) | n_items                         |  14 |          0.389 |              0.121 |  0.268 |  -0.328 |   0.579 |
| RMSE_SC normalised (binary) | n_users                         |  14 |          0.389 |              0.086 |  0.303 |  -0.463 |   0.667 |
| d_spec (binary)             | sparsity                        |  14 |          0.121 |              0.165 | -0.044 |  -0.397 |   0.369 |
| d_spec (binary)             | effective rank                  |  14 |          0.121 |              0.055 |  0.066 |  -0.33  |   0.444 |
| d_spec (binary)             | SVD RMSE                        |  14 |          0.121 |              0.187 | -0.066 |  -0.453 |   0.458 |
| d_spec (binary)             | mean interactions per user      |  14 |          0.121 |              0.13  | -0.009 |  -0.441 |   0.512 |
| d_spec (binary)             | popularity Gini                 |  14 |          0.121 |              0.499 | -0.378 |  -0.664 |   0.319 |
| d_spec (binary)             | popularity entropy (normalised) |  14 |          0.121 |              0.534 | -0.413 |  -0.713 |   0.355 |
| d_spec (binary)             | n_items                         |  14 |          0.121 |              0.121 |  0     |  -0.44  |   0.484 |
| d_spec (binary)             | n_users                         |  14 |          0.121 |              0.086 |  0.035 |  -0.561 |   0.517 |
| RMSE_SC raw (binary)        | sparsity                        |  14 |          0.121 |              0.165 | -0.044 |  -0.546 |   0.444 |
| RMSE_SC raw (binary)        | effective rank                  |  14 |          0.121 |              0.055 |  0.066 |  -0.399 |   0.445 |
| RMSE_SC raw (binary)        | SVD RMSE                        |  14 |          0.121 |              0.187 | -0.066 |  -0.528 |   0.472 |
| RMSE_SC raw (binary)        | mean interactions per user      |  14 |          0.121 |              0.13  | -0.009 |  -0.408 |   0.439 |
| RMSE_SC raw (binary)        | popularity Gini                 |  14 |          0.121 |              0.499 | -0.378 |  -0.723 |   0.36  |
| RMSE_SC raw (binary)        | popularity entropy (normalised) |  14 |          0.121 |              0.534 | -0.413 |  -0.746 |   0.371 |
| RMSE_SC raw (binary)        | n_items                         |  14 |          0.121 |              0.121 |  0     |  -0.464 |   0.504 |
| RMSE_SC raw (binary)        | n_users                         |  14 |          0.121 |              0.086 |  0.035 |  -0.552 |   0.476 |

## 7. Stopping epochs and time per model

| model      | family        |   runs |   failed | best_epoch_median   |   epochs_run_median |   epochs_run_mean |   share_reaching_100_epochs |   seconds_median |   seconds_mean |   seconds_max |   gpu_hours_total |
|:-----------|:--------------|-------:|---------:|:--------------------|--------------------:|------------------:|----------------------------:|-----------------:|---------------:|--------------:|------------------:|
| ItemKNN    | neighbourhood |     30 |        0 | 1.00                |                 1   |              1    |                        0    |            39.65 |          37.05 |         84.77 |              0.31 |
| BPR        | latent factor |     30 |        0 | 56.00               |                67   |             63.83 |                        0.17 |            65.15 |          68.93 |        212.4  |              0.57 |
| DMF        | latent factor |     30 |        0 | 16.00               |                27   |             32.17 |                        0    |            84.29 |          84.64 |        284.88 |              0.71 |
| ENMF       | latent factor |     30 |        3 | 100.00              |               100   |             87.52 |                        0.67 |            53.5  |          76.25 |        304.37 |              0.58 |
| NeuMF      | neural        |     30 |        0 | 11.00               |                22   |             31.7  |                        0    |           142.43 |         248.73 |       1057.54 |              2.07 |
| CDAE       | neural        |     30 |        0 | 26.50               |                37.5 |             48.8  |                        0.17 |            30.18 |          38.44 |         98.66 |              0.32 |
| EASE       | neural        |     30 |        0 |                     |                 0   |              0    |                        0    |            71.22 |         320.95 |       1436.16 |              2.67 |
| SpectralCF | graph         |     30 |        0 | 15.50               |                26.5 |             35    |                        0.03 |           162.81 |         190.42 |        512.37 |              1.59 |
| NGCF       | graph         |     30 |        0 | 55.50               |                66.5 |             69.9  |                        0.3  |           289.66 |         299.01 |        588.66 |              2.49 |
| LightGCN   | graph         |     30 |        0 | 96.00               |               100   |             75.93 |                        0.53 |           264.18 |         212.16 |        361.32 |              1.77 |
| SGL        | graph         |     30 |        0 | 77.50               |                88.5 |             74.73 |                        0.43 |           844.27 |         728.18 |       1241    |              6.07 |
| SimpleX    | graph         |     30 |        0 | 38.50               |                49.5 |             56.9  |                        0.23 |            61.21 |          81.1  |        260.66 |              0.68 |
| MultiDAE   | VAE           |     30 |        0 | 49.00               |                60   |             60.9  |                        0.2  |            40.53 |          57.46 |        252.42 |              0.48 |
| MultiVAE   | VAE           |     30 |        0 | 46.00               |                57   |             58.47 |                        0.2  |            39.4  |          54.57 |        257.84 |              0.45 |
| RecVAE     | VAE           |     30 |        0 | 26.50               |                37.5 |             49.67 |                        0.1  |            53.7  |          68.11 |        244.02 |              0.57 |
| NCEPLRec   | other         |     30 |        0 | 100.00              |               100   |            100    |                        1    |           171.16 |         170.59 |        401.1  |              1.42 |

## 8. Figure 1

![Figure 1](analysis/figure1_sub14m.png)

PDF: analysis/figure1_sub14m.pdf
