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

Final: 7 datasets, 15 instances (3 used in full, 1 seed; 4 with 3 seeds): Amazon_Electronics, foursquare_TKY, gowalla, mind, retailrocket-view, ta-feng, tmall-buy.

## 2. Models

Best-of set (15 models that complete on every instance):

| family        | model                                    |
|:--------------|:-----------------------------------------|
| neighbourhood | ItemKNN                                  |
| latent factor | BPR, DMF                                 |
| neural        | NeuMF, CDAE, EASE                        |
| graph         | SpectralCF, NGCF, LightGCN, SGL, SimpleX |
| VAE           | MultiDAE, MultiVAE, RecVAE               |
| other         | NCEPLRec                                 |

Dropped at the timing run (three original instances): ConvNCF, NNCF (GPU out of memory on all three), FISM (out of memory, GoodReads), MacridVAE (out of memory, DianPing), GCMC (over 45 min, DianPing), DGCF (over 45 min, GoodReads and DianPing).

Failed in the full run: ENMF on 0 instances (), GPU out of memory; excluded from best-of.

Best-of model chosen per instance: {'EASE': 13, 'SGL': 1, 'RecVAE': 1}. Families covered by the best-of set: all six. No ties at the top of validation NDCG@10.

## 3. Per dataset (sorted by the primary target)

| dataset            | best model (per seed)   |   best NDCG@10 |   most-popular NDCG@10 |   random NDCG@10 |   target log(best/MP) |   RMSE_SC norm |   d_spec |   seeds |
|:-------------------|:------------------------|---------------:|-----------------------:|-----------------:|----------------------:|---------------:|---------:|--------:|
| retailrocket-view  | EASE                    |        0.1265  |               0.005451 |        0.0002709 |               3.145   |          1.09  |   0.2423 |       1 |
| gowalla            | EASE, EASE, EASE        |        0.0844  |               0.01566  |        0.0001527 |               1.684   |          1.04  |   1.073  |       3 |
| mind               | RecVAE                  |        0.0248  |               0.01483  |        0.001728  |               0.5141  |          1.21  |   1.096  |       1 |
| ta-feng            | EASE, EASE, EASE        |        0.06297 |               0.04206  |        0.000472  |               0.4035  |          1.065 |   1.021  |       3 |
| foursquare_TKY     | SGL                     |        0.186   |               0.1493   |        0.001102  |               0.2197  |          1.141 |   0.4437 |       1 |
| tmall-buy          | EASE, EASE, EASE        |        0.04567 |               0.04053  |        0.0001612 |               0.1195  |          1.032 |   0.8062 |       3 |
| Amazon_Electronics | EASE, EASE, EASE        |        0.01083 |               0.01009  |        0.0001788 |               0.07104 |          1.041 |   0.8895 |       3 |

NDCG values are means over seeds; the target is the mean over seeds of the log ratio. Model metrics are stored by RecBole with 4 decimals; the references are exact.

## 4. Primary tests (H1, H2)

| hypothesis   | predictor                   | predicted_sign   |   n |   rho |   ci_lo |   ci_hi |     p |   p_holm | supported   |   partial_rho |   partial_ci_lo |   partial_ci_hi |   partial_p | adds_value   |
|:-------------|:----------------------------|:-----------------|----:|------:|--------:|--------:|------:|---------:|:------------|--------------:|----------------:|----------------:|------------:|:-------------|
| H1           | RMSE_SC normalised (binary) | -                |   7 | 0.321 |  -0.647 |   0.961 | 0.482 |    0.964 | False       |         0.294 |              -1 |               1 |       0.631 | False        |
| H2           | d_spec (binary)             | +                |   7 | 0.071 |  -0.87  |   0.957 | 0.879 |    0.964 | False       |         0.13  |              -1 |               1 |       0.835 | False        |

Spearman across datasets, bootstrap 95% percentile CI over datasets (2,000 resamples), Holm over the two two-sided p. Partial: Spearman controlling for sparsity and mean interactions per user; "adds_value" = partial CI excludes 0 in the predicted direction.

## 5. Full correlation table (primary target)

| variable                        | kind     |   n | rho    | ci_lo   | ci_hi   | p     |
|:--------------------------------|:---------|----:|:-------|:--------|:--------|:------|
| RMSE_SC normalised (binary)     | ours     |   7 | 0.321  | -0.647  | 0.961   | 0.482 |
| d_spec (binary)                 | ours     |   7 | 0.071  | -0.870  | 0.957   | 0.879 |
| RMSE_SC raw (binary)            | ours     |   7 | -0.464 | -1.000  | 0.750   | 0.294 |
| RMSE_SC normalised (ratings)    | ours     |   1 |        |         |         |       |
| d_spec (ratings)                | ours     |   1 |        |         |         |       |
| sparsity                        | baseline |   7 | -0.321 | -1.000  | 1.000   | 0.482 |
| effective rank                  | baseline |   7 | 0.179  | -0.750  | 1.000   | 0.702 |
| SVD RMSE                        | baseline |   7 | -0.500 | -0.961  | 0.519   | 0.253 |
| mean interactions per user      | baseline |   7 | 0.393  | -0.957  | 1.000   | 0.383 |
| popularity Gini                 | baseline |   7 | -0.286 | -0.765  | 1.000   | 0.535 |
| popularity entropy (normalised) | baseline |   7 | 0.357  | -0.887  | 1.000   | 0.432 |
| n_items                         | baseline |   7 | -0.071 | -0.887  | 0.750   | 0.879 |
| n_users                         | baseline |   7 | -0.286 | -0.887  | 1.000   | 0.535 |

## 6. Secondary analyses (exploratory)

| target                                                           | hypothesis          | predictor                    |   n | rho    | ci_lo   | ci_hi   | p     | ci_excludes_0_predicted   | partial_rho   | partial_ci_lo   | partial_ci_hi   |
|:-----------------------------------------------------------------|:--------------------|:-----------------------------|----:|:-------|:--------|:--------|:------|:--------------------------|:--------------|:----------------|:----------------|
| log(best/most-popular) P@10                                      | H1                  | RMSE_SC normalised (binary)  |   7 | -0.179 | -0.765  | 0.870   | 0.702 | False                     | -0.063        | -1.000          | 1.000           |
| log(best/most-popular) P@10                                      | H2                  | d_spec (binary)              |   7 | -0.107 | -0.887  | 0.887   | 0.819 | False                     | 0.003         | -1.000          | 1.000           |
| log(best/most-popular) RECALL@10                                 | H1                  | RMSE_SC normalised (binary)  |   7 | -0.179 | -0.765  | 0.867   | 0.702 | False                     | 0.027         | -1.000          | 1.000           |
| log(best/most-popular) RECALL@10                                 | H2                  | d_spec (binary)              |   7 | -0.107 | -0.882  | 0.887   | 0.819 | False                     | 0.169         | -1.000          | 1.000           |
| log(best/most-popular) MRR@10                                    | H1                  | RMSE_SC normalised (binary)  |   7 | 0.286  | -0.750  | 1.000   | 0.535 | False                     | 0.461         | -1.000          | 1.000           |
| log(best/most-popular) MRR@10                                    | H2                  | d_spec (binary)              |   7 | 0.179  | -0.765  | 1.000   | 0.702 | False                     | 0.263         | -1.000          | 1.000           |
| log(best/most-popular) P@20                                      | H1                  | RMSE_SC normalised (binary)  |   7 | -0.143 | -0.882  | 0.882   | 0.760 | False                     | -0.049        | -1.000          | 1.000           |
| log(best/most-popular) P@20                                      | H2                  | d_spec (binary)              |   7 | -0.393 | -0.961  | 0.692   | 0.383 | False                     | -0.293        | -1.000          | 1.000           |
| log(best/most-popular) RECALL@20                                 | H1                  | RMSE_SC normalised (binary)  |   7 | -0.321 | -1.000  | 0.686   | 0.482 | False                     | -0.097        | -1.000          | 1.000           |
| log(best/most-popular) RECALL@20                                 | H2                  | d_spec (binary)              |   7 | -0.357 | -1.000  | 0.765   | 0.432 | False                     | -0.098        | -1.000          | 1.000           |
| log(best/most-popular) NDCG@20                                   | H1                  | RMSE_SC normalised (binary)  |   7 | 0.321  | -0.647  | 0.961   | 0.482 | False                     | 0.294         | -1.000          | 1.000           |
| log(best/most-popular) NDCG@20                                   | H2                  | d_spec (binary)              |   7 | 0.071  | -0.870  | 0.957   | 0.879 | False                     | 0.130         | -1.000          | 1.000           |
| log(best/most-popular) MRR@20                                    | H1                  | RMSE_SC normalised (binary)  |   7 | 0.286  | -0.750  | 1.000   | 0.535 | False                     | 0.461         | -1.000          | 1.000           |
| log(best/most-popular) MRR@20                                    | H2                  | d_spec (binary)              |   7 | 0.179  | -0.765  | 1.000   | 0.702 | False                     | 0.263         | -1.000          | 1.000           |
| log(best/random) NDCG@10                                         | H1                  | RMSE_SC normalised (binary)  |   7 | -0.500 | -1.000  | 0.680   | 0.253 | False                     | -0.335        | -1.000          | 1.000           |
| log(best/random) NDCG@10                                         | H2                  | d_spec (binary)              |   7 | -0.393 | -1.000  | 0.647   | 0.383 | False                     | -0.078        | -1.000          | 1.000           |
| log(most-popular/random) NDCG@10                                 | H1                  | RMSE_SC normalised (binary)  |   7 | -0.607 | -1.000  | 0.434   | 0.148 | False                     | -0.787        | -1.000          | 0.175           |
| log(most-popular/random) NDCG@10                                 | H2                  | d_spec (binary)              |   7 | -0.286 | -0.957  | 1.000   | 0.535 | False                     | -0.100        | -1.000          | 1.000           |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H1                  | RMSE_SC normalised (binary)  |   7 | -0.036 | -0.882  | 1.000   | 0.939 | False                     | 0.595         | -1.000          | 1.000           |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H2                  | d_spec (binary)              |   7 | -0.500 | -1.000  | 0.630   | 0.253 | False                     | -0.287        | -1.000          | 1.000           |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H1                  | RMSE_SC normalised (binary)  |   7 | 0.321  | -0.647  | 0.961   | 0.482 | False                     | 0.294         | -1.000          | 1.000           |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H2                  | d_spec (binary)              |   7 | 0.071  | -0.870  | 0.957   | 0.879 | False                     | 0.130         | -1.000          | 1.000           |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |   7 | 0.214  | -0.699  | 0.957   | 0.645 | False                     | 0.300         | -0.976          | 1.000           |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |   7 | 0.000  | -0.962  | 0.852   | 1.000 | False                     | 0.186         | -1.000          | 1.000           |
| best of family latent factor: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |   7 | 0.429  | -0.647  | 1.000   | 0.337 | False                     | 0.517         | -1.000          | 1.000           |
| best of family latent factor: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |   7 | -0.179 | -0.944  | 1.000   | 0.702 | False                     | -0.135        | -1.000          | 1.000           |
| best of family neural: log(model/most-popular) NDCG@10           | H1                  | RMSE_SC normalised (binary)  |   7 | 0.321  | -0.647  | 0.961   | 0.482 | False                     | 0.294         | -1.000          | 1.000           |
| best of family neural: log(model/most-popular) NDCG@10           | H2                  | d_spec (binary)              |   7 | 0.071  | -0.870  | 0.957   | 0.879 | False                     | 0.130         | -1.000          | 1.000           |
| best of family graph: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |   7 | 0.464  | -0.585  | 1.000   | 0.294 | False                     | 0.476         | -1.000          | 1.000           |
| best of family graph: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |   7 | 0.000  | -0.870  | 1.000   | 1.000 | False                     | 0.005         | -1.000          | 1.000           |
| best of family VAE: log(model/most-popular) NDCG@10              | H1                  | RMSE_SC normalised (binary)  |   7 | 0.464  | -0.585  | 1.000   | 0.294 | False                     | 0.476         | -1.000          | 1.000           |
| best of family VAE: log(model/most-popular) NDCG@10              | H2                  | d_spec (binary)              |   7 | 0.000  | -0.870  | 1.000   | 1.000 | False                     | 0.005         | -1.000          | 1.000           |
| best of family other: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |   7 | 0.286  | -0.698  | 1.000   | 0.535 | False                     | 0.468         | -0.976          | 1.000           |
| best of family other: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |   7 | 0.036  | -0.867  | 0.957   | 0.939 | False                     | 0.232         | -1.000          | 1.000           |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC raw (binary)         |   7 | -0.464 | -1.000  | 0.750   | 0.294 | False                     | -0.352        | -1.000          | 0.754           |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC normalised (ratings) |   1 |        |         |         |       | False                     |               |                 |                 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | d_spec (ratings)             |   1 |        |         |         |       | False                     |               |                 |                 |

|rho| differences, ours minus baseline (primary target, paired bootstrap):

| ours                        | baseline                        |   n |   abs_rho_ours |   abs_rho_baseline |   diff |   ci_lo |   ci_hi |
|:----------------------------|:--------------------------------|----:|---------------:|-------------------:|-------:|--------:|--------:|
| RMSE_SC normalised (binary) | sparsity                        |   7 |          0.321 |              0.321 |  0     |  -0.717 |   0.567 |
| RMSE_SC normalised (binary) | effective rank                  |   7 |          0.321 |              0.179 |  0.143 |  -0.885 |   0.741 |
| RMSE_SC normalised (binary) | SVD RMSE                        |   7 |          0.321 |              0.5   | -0.179 |  -0.49  |   0.314 |
| RMSE_SC normalised (binary) | mean interactions per user      |   7 |          0.321 |              0.393 | -0.071 |  -0.808 |   0.588 |
| RMSE_SC normalised (binary) | popularity Gini                 |   7 |          0.321 |              0.286 |  0.036 |  -0.588 |   0.626 |
| RMSE_SC normalised (binary) | popularity entropy (normalised) |   7 |          0.321 |              0.357 | -0.036 |  -0.717 |   0.667 |
| RMSE_SC normalised (binary) | n_items                         |   7 |          0.321 |              0.071 |  0.25  |  -0.415 |   0.556 |
| RMSE_SC normalised (binary) | n_users                         |   7 |          0.321 |              0.286 |  0.036 |  -0.808 |   0.588 |
| d_spec (binary)             | sparsity                        |   7 |          0.071 |              0.321 | -0.25  |  -0.815 |   0.778 |
| d_spec (binary)             | effective rank                  |   7 |          0.071 |              0.179 | -0.107 |  -0.885 |   0.784 |
| d_spec (binary)             | SVD RMSE                        |   7 |          0.071 |              0.5   | -0.429 |  -0.706 |   0.707 |
| d_spec (binary)             | mean interactions per user      |   7 |          0.071 |              0.393 | -0.321 |  -0.834 |   0.741 |
| d_spec (binary)             | popularity Gini                 |   7 |          0.071 |              0.286 | -0.214 |  -0.588 |   0.731 |
| d_spec (binary)             | popularity entropy (normalised) |   7 |          0.071 |              0.357 | -0.286 |  -0.706 |   0.778 |
| d_spec (binary)             | n_items                         |   7 |          0.071 |              0.071 |  0     |  -0.6   |   0.778 |
| d_spec (binary)             | n_users                         |   7 |          0.071 |              0.286 | -0.214 |  -0.87  |   0.706 |
| RMSE_SC raw (binary)        | sparsity                        |   7 |          0.464 |              0.321 |  0.143 |  -0.6   |   0.577 |
| RMSE_SC raw (binary)        | effective rank                  |   7 |          0.464 |              0.179 |  0.286 |  -0.875 |   0.8   |
| RMSE_SC raw (binary)        | SVD RMSE                        |   7 |          0.464 |              0.5   | -0.036 |  -0.6   |   0.627 |
| RMSE_SC raw (binary)        | mean interactions per user      |   7 |          0.464 |              0.393 |  0.071 |  -0.259 |   0.353 |
| RMSE_SC raw (binary)        | popularity Gini                 |   7 |          0.464 |              0.286 |  0.179 |  -0.63  |   0.846 |
| RMSE_SC raw (binary)        | popularity entropy (normalised) |   7 |          0.464 |              0.357 |  0.107 |  -0.778 |   0.846 |
| RMSE_SC raw (binary)        | n_items                         |   7 |          0.464 |              0.071 |  0.393 |  -0.566 |   0.846 |
| RMSE_SC raw (binary)        | n_users                         |   7 |          0.464 |              0.286 |  0.179 |  -0.667 |   0.566 |

## 7. Stopping epochs and time per model

| model      | family        |   runs |   failed | best_epoch_median   |   epochs_run_median |   epochs_run_mean |   share_reaching_100_epochs |   seconds_median |   seconds_mean |   seconds_max |   gpu_hours_total |
|:-----------|:--------------|-------:|---------:|:--------------------|--------------------:|------------------:|----------------------------:|-----------------:|---------------:|--------------:|------------------:|
| ItemKNN    | neighbourhood |     15 |        0 | 1.00                |                   1 |              1    |                        0    |            77.08 |         142.8  |        354.33 |              0.6  |
| BPR        | latent factor |     15 |        0 | 35.00               |                  46 |             45.73 |                        0.07 |           116.62 |         155.65 |        575.29 |              0.65 |
| DMF        | latent factor |     15 |        0 | 8.00                |                  19 |             27.8  |                        0    |           168.23 |         197.85 |        756.53 |              0.82 |
| ENMF       | latent factor |     15 |        0 | 63.00               |                  74 |             63.73 |                        0.27 |           167.59 |         232    |       1042.77 |              0.97 |
| NeuMF      | neural        |     15 |        0 | 20.00               |                  31 |             31.6  |                        0    |           847.03 |         888.17 |       2096.95 |              3.7  |
| CDAE       | neural        |     15 |        0 | 31.00               |                  42 |             54.27 |                        0.33 |           109.68 |         191.86 |       1136.63 |              0.8  |
| EASE       | neural        |     15 |        0 |                     |                   0 |              0    |                        0    |          1103.66 |        1169.98 |       3041.71 |              4.87 |
| SpectralCF | graph         |     15 |        0 | 16.00               |                  27 |             25.27 |                        0    |           227.79 |         285.46 |       1228.64 |              1.19 |
| NGCF       | graph         |     15 |        0 | 52.00               |                  63 |             73.2  |                        0.33 |           502.86 |         547.13 |       1643.81 |              2.28 |
| LightGCN   | graph         |     15 |        0 | 84.00               |                  95 |             70.73 |                        0.4  |           433.89 |         387.92 |       1395.92 |              1.62 |
| SGL        | graph         |     15 |        0 | 36.00               |                  47 |             59.47 |                        0.27 |           765.8  |         847.34 |       1534.69 |              3.53 |
| SimpleX    | graph         |     15 |        0 | 54.00               |                  65 |             61.47 |                        0.33 |           131.84 |         261.43 |       1313.24 |              1.09 |
| MultiDAE   | VAE           |     15 |        0 | 19.00               |                  30 |             33.73 |                        0    |           102.51 |         163.49 |        821.87 |              0.68 |
| MultiVAE   | VAE           |     15 |        0 | 18.00               |                  29 |             32.87 |                        0    |            94.29 |         161.59 |        739.67 |              0.67 |
| RecVAE     | VAE           |     15 |        0 | 15.00               |                  26 |             29.73 |                        0    |           105.51 |         233.24 |        708.15 |              0.97 |
| NCEPLRec   | other         |     15 |        0 | 100.00              |                 100 |            100    |                        1    |           373.72 |         670.99 |       1992.66 |              2.8  |

## 8. Figure 1

![Figure 1](analysis/figure1_add7.png)

PDF: analysis/figure1_add7.pdf
