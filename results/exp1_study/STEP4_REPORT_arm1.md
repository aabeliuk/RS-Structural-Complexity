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

Final: 14 datasets, 14 instances (14 used in full, 1 seed; 0 with 3 seeds): BeerAdvocate, Behance, Food, KGRec-music, RentTheRunway, book-crossing, foursquare_TKY, lastfm, mind, ml-1m, pinterest, retailrocket-view, steam, ta-feng.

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

Failed in the full run: ENMF on 2 instances (BeerAdvocate__full, book-crossing__full), GPU out of memory; excluded from best-of.

Failed in the full run: SGL on 2 instances (BeerAdvocate__full, pinterest__full), GPU out of memory; excluded from best-of.

Best-of model chosen per instance: {'EASE': 8, 'RecVAE': 2, 'MultiVAE': 1, 'NCEPLRec': 1, 'LightGCN': 1, 'SpectralCF': 1}. Families covered by the best-of set: all six. No ties at the top of validation NDCG@10.

## 3. Per dataset (sorted by the primary target)

| dataset           | best model (per seed)   |   best NDCG@10 |   most-popular NDCG@10 |   random NDCG@10 |   target log(best/MP) |   RMSE_SC norm |   d_spec |   seeds |
|:------------------|:------------------------|---------------:|-----------------------:|-----------------:|----------------------:|---------------:|---------:|--------:|
| retailrocket-view | EASE                    |         0.1265 |               0.005451 |        0.0002709 |               3.145   |          1.09  |   0.2423 |       1 |
| pinterest         | EASE                    |         0.069  |               0.004926 |        0.0005871 |               2.64    |          1.018 |   2.912  |       1 |
| KGRec-music       | NCEPLRec                |         0.3922 |               0.03655  |        0.001666  |               2.373   |          1.046 |   3.387  |       1 |
| book-crossing     | EASE                    |         0.0587 |               0.01243  |        0.0001801 |               1.552   |          1.089 |   0.4943 |       1 |
| lastfm            | RecVAE                  |         0.2344 |               0.06533  |        0.002373  |               1.278   |          1.2   |   0.5861 |       1 |
| Behance           | EASE                    |         0.0204 |               0.007104 |        0.0002023 |               1.055   |          1.054 |   1.275  |       1 |
| RentTheRunway     | EASE                    |         0.0083 |               0.003698 |        0.001465  |               0.8085  |          1.107 |   0.1146 |       1 |
| mind              | RecVAE                  |         0.0248 |               0.01483  |        0.001728  |               0.5141  |          1.21  |   1.096  |       1 |
| BeerAdvocate      | EASE                    |         0.0426 |               0.02592  |        0.0005757 |               0.497   |          1.07  |   3.736  |       1 |
| ta-feng           | EASE                    |         0.067  |               0.04272  |        0.0003714 |               0.4501  |          1.057 |   1.546  |       1 |
| ml-1m             | EASE                    |         0.0818 |               0.06381  |        0.00574   |               0.2484  |          1.105 |   4.092  |       1 |
| foursquare_TKY    | LightGCN                |         0.1903 |               0.1493   |        0.001102  |               0.2425  |          1.141 |   0.4437 |       1 |
| Food              | MultiVAE                |         0.0155 |               0.01265  |        0.0001537 |               0.2034  |          1.075 |   0.3389 |       1 |
| steam             | SpectralCF              |         0.0638 |               0.0595   |        0.001186  |               0.06986 |          1.187 |   1.446  |       1 |

NDCG values are means over seeds; the target is the mean over seeds of the log ratio. Model metrics are stored by RecBole with 4 decimals; the references are exact.

## 4. Primary tests (H1, H2)

| hypothesis   | predictor                   | predicted_sign   |   n |    rho |   ci_lo |   ci_hi |     p |   p_holm | supported   |   partial_rho |   partial_ci_lo |   partial_ci_hi |   partial_p | adds_value   |
|:-------------|:----------------------------|:-----------------|----:|-------:|--------:|--------:|------:|---------:|:------------|--------------:|----------------:|----------------:|------------:|:-------------|
| H1           | RMSE_SC normalised (binary) | -                |  14 | -0.367 |  -0.809 |   0.177 | 0.197 |    0.393 | False       |        -0.403 |          -0.889 |           0.353 |       0.193 | False        |
| H2           | d_spec (binary)             | +                |  14 | -0.077 |  -0.662 |   0.535 | 0.794 |    0.794 | False       |         0.046 |          -0.652 |           0.65  |       0.888 | False        |

Spearman across datasets, bootstrap 95% percentile CI over datasets (2,000 resamples), Holm over the two two-sided p. Partial: Spearman controlling for sparsity and mean interactions per user; "adds_value" = partial CI excludes 0 in the predicted direction.

## 5. Full correlation table (primary target)

| variable                        | kind     |   n |    rho |   ci_lo |   ci_hi |     p |
|:--------------------------------|:---------|----:|-------:|--------:|--------:|------:|
| RMSE_SC normalised (binary)     | ours     |  14 | -0.367 |  -0.809 |   0.177 | 0.197 |
| d_spec (binary)                 | ours     |  14 | -0.077 |  -0.662 |   0.535 | 0.794 |
| RMSE_SC raw (binary)            | ours     |  14 | -0.121 |  -0.639 |   0.44  | 0.681 |
| RMSE_SC normalised (ratings)    | ours     |   4 |  0.8   |  -1     |   1     | 0.2   |
| d_spec (ratings)                | ours     |   4 |  0.4   |  -1     |   1     | 0.6   |
| sparsity                        | baseline |  14 |  0.178 |  -0.47  |   0.76  | 0.543 |
| effective rank                  | baseline |  14 |  0.055 |  -0.494 |   0.608 | 0.852 |
| SVD RMSE                        | baseline |  14 |  0.174 |  -0.429 |   0.707 | 0.553 |
| mean interactions per user      | baseline |  14 | -0.13  |  -0.59  |   0.456 | 0.659 |
| popularity Gini                 | baseline |  14 | -0.464 |  -0.838 |   0.088 | 0.095 |
| popularity entropy (normalised) | baseline |  14 |  0.525 |  -0.106 |   0.891 | 0.054 |
| n_items                         | baseline |  14 |  0.09  |  -0.441 |   0.582 | 0.759 |
| n_users                         | baseline |  14 |  0.042 |  -0.551 |   0.612 | 0.887 |

## 6. Secondary analyses (exploratory)

| target                                                           | hypothesis          | predictor                    |   n |    rho |   ci_lo |   ci_hi |     p | ci_excludes_0_predicted   |   partial_rho |   partial_ci_lo |   partial_ci_hi |
|:-----------------------------------------------------------------|:--------------------|:-----------------------------|----:|-------:|--------:|--------:|------:|:--------------------------|--------------:|----------------:|----------------:|
| log(best/most-popular) P@10                                      | H1                  | RMSE_SC normalised (binary)  |  14 | -0.376 |  -0.792 |   0.161 | 0.185 | False                     |        -0.421 |          -0.891 |           0.35  |
| log(best/most-popular) P@10                                      | H2                  | d_spec (binary)              |  14 | -0.152 |  -0.706 |   0.497 | 0.605 | False                     |        -0.01  |          -0.684 |           0.617 |
| log(best/most-popular) RECALL@10                                 | H1                  | RMSE_SC normalised (binary)  |  14 | -0.473 |  -0.861 |   0.061 | 0.088 | False                     |        -0.459 |          -0.914 |           0.283 |
| log(best/most-popular) RECALL@10                                 | H2                  | d_spec (binary)              |  14 | -0.007 |  -0.594 |   0.582 | 0.982 | False                     |         0.09  |          -0.69  |           0.685 |
| log(best/most-popular) MRR@10                                    | H1                  | RMSE_SC normalised (binary)  |  14 | -0.402 |  -0.838 |   0.15  | 0.154 | False                     |        -0.418 |          -0.896 |           0.353 |
| log(best/most-popular) MRR@10                                    | H2                  | d_spec (binary)              |  14 | -0.13  |  -0.684 |   0.471 | 0.659 | False                     |         0.043 |          -0.667 |           0.67  |
| log(best/most-popular) P@20                                      | H1                  | RMSE_SC normalised (binary)  |  14 | -0.336 |  -0.781 |   0.214 | 0.24  | False                     |        -0.363 |          -0.869 |           0.434 |
| log(best/most-popular) P@20                                      | H2                  | d_spec (binary)              |  14 | -0.174 |  -0.739 |   0.48  | 0.553 | False                     |        -0.095 |          -0.796 |           0.567 |
| log(best/most-popular) RECALL@20                                 | H1                  | RMSE_SC normalised (binary)  |  14 | -0.446 |  -0.879 |   0.128 | 0.11  | False                     |        -0.415 |          -0.907 |           0.298 |
| log(best/most-popular) RECALL@20                                 | H2                  | d_spec (binary)              |  14 |  0.002 |  -0.564 |   0.583 | 0.994 | False                     |         0.034 |          -0.713 |           0.65  |
| log(best/most-popular) NDCG@20                                   | H1                  | RMSE_SC normalised (binary)  |  14 | -0.451 |  -0.847 |   0.081 | 0.106 | False                     |        -0.454 |          -0.907 |           0.285 |
| log(best/most-popular) NDCG@20                                   | H2                  | d_spec (binary)              |  14 | -0.037 |  -0.621 |   0.562 | 0.899 | False                     |         0.082 |          -0.663 |           0.684 |
| log(best/most-popular) MRR@20                                    | H1                  | RMSE_SC normalised (binary)  |  14 | -0.367 |  -0.809 |   0.177 | 0.197 | False                     |        -0.403 |          -0.889 |           0.353 |
| log(best/most-popular) MRR@20                                    | H2                  | d_spec (binary)              |  14 | -0.077 |  -0.662 |   0.535 | 0.794 | False                     |         0.046 |          -0.652 |           0.65  |
| log(best/random) NDCG@10                                         | H1                  | RMSE_SC normalised (binary)  |  14 | -0.486 |  -0.754 |  -0.029 | 0.078 | True                      |        -0.268 |          -0.731 |           0.545 |
| log(best/random) NDCG@10                                         | H2                  | d_spec (binary)              |  14 | -0.13  |  -0.75  |   0.542 | 0.659 | False                     |        -0.009 |          -0.718 |           0.765 |
| log(most-popular/random) NDCG@10                                 | H1                  | RMSE_SC normalised (binary)  |  14 | -0.046 |  -0.663 |   0.531 | 0.876 | False                     |         0.362 |          -0.489 |           0.871 |
| log(most-popular/random) NDCG@10                                 | H2                  | d_spec (binary)              |  14 | -0.068 |  -0.667 |   0.541 | 0.817 | False                     |        -0.154 |          -0.747 |           0.652 |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H1                  | RMSE_SC normalised (binary)  |  14 | -0.473 |  -0.918 |   0.153 | 0.088 | False                     |        -0.401 |          -0.914 |           0.328 |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H2                  | d_spec (binary)              |  14 | -0.042 |  -0.567 |   0.531 | 0.887 | False                     |        -0.064 |          -0.733 |           0.589 |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H1                  | RMSE_SC normalised (binary)  |  14 | -0.407 |  -0.826 |   0.111 | 0.149 | False                     |        -0.423 |          -0.899 |           0.318 |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H2                  | d_spec (binary)              |  14 | -0.051 |  -0.634 |   0.55  | 0.864 | False                     |         0.061 |          -0.652 |           0.65  |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |  14 | -0.451 |  -0.852 |   0.065 | 0.106 | False                     |        -0.423 |          -0.895 |           0.343 |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |  14 |  0.121 |  -0.573 |   0.698 | 0.681 | False                     |         0.203 |          -0.544 |           0.721 |
| best of family latent factor: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |  14 | -0.319 |  -0.845 |   0.288 | 0.267 | False                     |        -0.355 |          -0.91  |           0.402 |
| best of family latent factor: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |  14 | -0.002 |  -0.573 |   0.597 | 0.994 | False                     |        -0.019 |          -0.688 |           0.612 |
| best of family neural: log(model/most-popular) NDCG@10           | H1                  | RMSE_SC normalised (binary)  |  14 | -0.38  |  -0.821 |   0.156 | 0.18  | False                     |        -0.42  |          -0.904 |           0.334 |
| best of family neural: log(model/most-popular) NDCG@10           | H2                  | d_spec (binary)              |  14 | -0.024 |  -0.627 |   0.604 | 0.935 | False                     |         0.088 |          -0.639 |           0.657 |
| best of family graph: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |  14 | -0.314 |  -0.782 |   0.277 | 0.274 | False                     |        -0.31  |          -0.83  |           0.517 |
| best of family graph: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |  14 | -0.051 |  -0.604 |   0.547 | 0.864 | False                     |        -0.04  |          -0.672 |           0.59  |
| best of family VAE: log(model/most-popular) NDCG@10              | H1                  | RMSE_SC normalised (binary)  |  14 | -0.275 |  -0.764 |   0.317 | 0.342 | False                     |        -0.29  |          -0.827 |           0.547 |
| best of family VAE: log(model/most-popular) NDCG@10              | H2                  | d_spec (binary)              |  14 | -0.077 |  -0.635 |   0.512 | 0.794 | False                     |        -0.055 |          -0.678 |           0.592 |
| best of family other: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |  14 | -0.53  |  -0.898 |   0.025 | 0.051 | False                     |        -0.464 |          -0.924 |           0.261 |
| best of family other: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |  14 |  0.042 |  -0.55  |   0.567 | 0.887 | False                     |         0.127 |          -0.685 |           0.705 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC raw (binary)         |  14 | -0.121 |  -0.639 |   0.44  | 0.681 | False                     |        -0.591 |          -0.906 |           0.312 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC normalised (ratings) |   4 |  0.8   |  -1     |   1     | 0.2   | False                     |         1     |          -1     |           1     |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | d_spec (ratings)             |   4 |  0.4   |  -1     |   1     | 0.6   | False                     |         1     |          -1     |           1     |

|rho| differences, ours minus baseline (primary target, paired bootstrap):

| ours                        | baseline                        |   n |   abs_rho_ours |   abs_rho_baseline |   diff |   ci_lo |   ci_hi |
|:----------------------------|:--------------------------------|----:|---------------:|-------------------:|-------:|--------:|--------:|
| RMSE_SC normalised (binary) | sparsity                        |  14 |          0.367 |              0.178 |  0.189 |  -0.502 |   0.65  |
| RMSE_SC normalised (binary) | effective rank                  |  14 |          0.367 |              0.055 |  0.312 |  -0.396 |   0.67  |
| RMSE_SC normalised (binary) | SVD RMSE                        |  14 |          0.367 |              0.174 |  0.193 |  -0.378 |   0.582 |
| RMSE_SC normalised (binary) | mean interactions per user      |  14 |          0.367 |              0.13  |  0.237 |  -0.44  |   0.677 |
| RMSE_SC normalised (binary) | popularity Gini                 |  14 |          0.367 |              0.464 | -0.097 |  -0.616 |   0.496 |
| RMSE_SC normalised (binary) | popularity entropy (normalised) |  14 |          0.367 |              0.525 | -0.158 |  -0.633 |   0.36  |
| RMSE_SC normalised (binary) | n_items                         |  14 |          0.367 |              0.09  |  0.277 |  -0.326 |   0.61  |
| RMSE_SC normalised (binary) | n_users                         |  14 |          0.367 |              0.042 |  0.325 |  -0.407 |   0.643 |
| d_spec (binary)             | sparsity                        |  14 |          0.077 |              0.178 | -0.101 |  -0.451 |   0.369 |
| d_spec (binary)             | effective rank                  |  14 |          0.077 |              0.055 |  0.022 |  -0.349 |   0.405 |
| d_spec (binary)             | SVD RMSE                        |  14 |          0.077 |              0.174 | -0.097 |  -0.48  |   0.46  |
| d_spec (binary)             | mean interactions per user      |  14 |          0.077 |              0.13  | -0.053 |  -0.442 |   0.484 |
| d_spec (binary)             | popularity Gini                 |  14 |          0.077 |              0.464 | -0.387 |  -0.652 |   0.319 |
| d_spec (binary)             | popularity entropy (normalised) |  14 |          0.077 |              0.525 | -0.448 |  -0.744 |   0.33  |
| d_spec (binary)             | n_items                         |  14 |          0.077 |              0.09  | -0.013 |  -0.43  |   0.505 |
| d_spec (binary)             | n_users                         |  14 |          0.077 |              0.042 |  0.035 |  -0.485 |   0.527 |
| RMSE_SC raw (binary)        | sparsity                        |  14 |          0.121 |              0.178 | -0.057 |  -0.563 |   0.448 |
| RMSE_SC raw (binary)        | effective rank                  |  14 |          0.121 |              0.055 |  0.066 |  -0.399 |   0.445 |
| RMSE_SC raw (binary)        | SVD RMSE                        |  14 |          0.121 |              0.174 | -0.053 |  -0.536 |   0.459 |
| RMSE_SC raw (binary)        | mean interactions per user      |  14 |          0.121 |              0.13  | -0.009 |  -0.408 |   0.439 |
| RMSE_SC raw (binary)        | popularity Gini                 |  14 |          0.121 |              0.464 | -0.343 |  -0.704 |   0.391 |
| RMSE_SC raw (binary)        | popularity entropy (normalised) |  14 |          0.121 |              0.525 | -0.404 |  -0.77  |   0.369 |
| RMSE_SC raw (binary)        | n_items                         |  14 |          0.121 |              0.09  |  0.031 |  -0.444 |   0.513 |
| RMSE_SC raw (binary)        | n_users                         |  14 |          0.121 |              0.042 |  0.079 |  -0.456 |   0.501 |

## 7. Stopping epochs and time per model

| model      | family        |   runs |   failed | best_epoch_median   |   epochs_run_median |   epochs_run_mean |   share_reaching_100_epochs |   seconds_median |   seconds_mean |   seconds_max |   gpu_hours_total |
|:-----------|:--------------|-------:|---------:|:--------------------|--------------------:|------------------:|----------------------------:|-----------------:|---------------:|--------------:|------------------:|
| ItemKNN    | neighbourhood |     14 |        0 | 1.00                |                 1   |              1    |                        0    |            55.59 |          57.77 |        151.63 |              0.22 |
| BPR        | latent factor |     14 |        0 | 45.50               |                56.5 |             59.79 |                        0.14 |            97.49 |          97.9  |        248.32 |              0.38 |
| DMF        | latent factor |     14 |        0 | 16.50               |                27.5 |             31.64 |                        0    |           129.33 |         146.42 |        501.2  |              0.57 |
| ENMF       | latent factor |     14 |        2 | 88.50               |                95   |             82    |                        0.5  |            50    |         120.75 |        336.97 |              0.41 |
| NeuMF      | neural        |     14 |        0 | 9.50                |                20.5 |             27.5  |                        0    |           177.45 |         340.46 |       1366.56 |              1.32 |
| CDAE       | neural        |     14 |        0 | 27.00               |                38   |             46.71 |                        0.14 |            36.78 |          60.71 |        247.94 |              0.24 |
| EASE       | neural        |     14 |        0 |                     |                 0   |              0    |                        0    |           103.79 |         636.04 |       3579.83 |              2.47 |
| SpectralCF | graph         |     14 |        0 | 10.50               |                21.5 |             34.93 |                        0.07 |           273.23 |         923.84 |       4588.51 |              3.59 |
| NGCF       | graph         |     14 |        0 | 56.50               |                67.5 |             72.07 |                        0.43 |           647.4  |         744.77 |       2179.15 |              2.9  |
| LightGCN   | graph         |     14 |        0 | 76.00               |                87   |             75.29 |                        0.43 |           581.95 |         709.96 |       2839.88 |              2.76 |
| SGL        | graph         |     14 |        2 | 72.00               |                83   |             69.67 |                        0.33 |           759.43 |        1160.19 |       3565.01 |              6.87 |
| SimpleX    | graph         |     14 |        0 | 47.50               |                58.5 |             59.14 |                        0.21 |           114.3  |         125.1  |        317.51 |              0.49 |
| MultiDAE   | VAE           |     14 |        0 | 44.00               |                55   |             57.86 |                        0.14 |            60.32 |          83.46 |        177.73 |              0.32 |
| MultiVAE   | VAE           |     14 |        0 | 50.50               |                61.5 |             58.5  |                        0.14 |            59.03 |          82.2  |        182.87 |              0.32 |
| RecVAE     | VAE           |     14 |        0 | 23.50               |                34.5 |             45.93 |                        0.07 |            94.22 |         100.43 |        195.94 |              0.39 |
| NCEPLRec   | other         |     14 |        0 | 100.00              |               100   |            100    |                        1    |           240.13 |         295.12 |        662.48 |              1.15 |

## 8. Figure 1

![Figure 1](analysis/figure1_arm1.png)

PDF: analysis/figure1_arm1.pdf
