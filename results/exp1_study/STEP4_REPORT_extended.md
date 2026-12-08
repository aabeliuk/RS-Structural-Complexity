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

Final: 27 datasets, 69 instances (6 used in full, 1 seed; 21 with 3 seeds): Amazon_Books, Amazon_Electronics, Amazon_Grocery_and_Gourmet_Food, Amazon_Movies_and_TV, BeerAdvocate, Behance, DianPing, Food, GoodReads, RateBeer, RentTheRunway, Twitch-100k, anime, book-crossing, foursquare_TKY, gowalla, lastfm, mind, ml-1m, netflix, pinterest, retailrocket-view, steam, ta-feng, tmall-buy, yahoo-music, yelp2022.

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

Failed in the full run: ENMF on 7 instances (GoodReads__b400k_s0, RateBeer__b400k_s0, RateBeer__b400k_s1, RateBeer__b400k_s2, book-crossing__b400k_s0, book-crossing__b400k_s1, book-crossing__b400k_s2), GPU out of memory; excluded from best-of.

Best-of model chosen per instance: {'EASE': 53, 'SGL': 5, 'RecVAE': 5, 'MultiVAE': 2, 'ItemKNN': 2, 'MultiDAE': 1, 'SpectralCF': 1}. Families covered by the best-of set: all six. No ties at the top of validation NDCG@10.

## 3. Per dataset (sorted by the primary target)

| dataset                         | best model (per seed)        |   best NDCG@10 |   most-popular NDCG@10 |   random NDCG@10 |   target log(best/MP) |   RMSE_SC norm |   d_spec |   seeds |
|:--------------------------------|:-----------------------------|---------------:|-----------------------:|-----------------:|----------------------:|---------------:|---------:|--------:|
| DianPing                        | EASE, EASE, EASE             |        0.01483 |              0.0004355 |        0.0001478 |               3.547   |          1.023 |   0.3348 |       3 |
| retailrocket-view               | EASE                         |        0.1265  |              0.005451  |        0.0002709 |               3.145   |          1.09  |   0.2423 |       1 |
| pinterest                       | EASE, EASE, EASE             |        0.05883 |              0.004984  |        0.0006272 |               2.471   |          1.024 |   1.325  |       3 |
| Amazon_Books                    | EASE, EASE, EASE             |        0.03613 |              0.00538   |        0.0001438 |               1.905   |          1.032 |   0.8165 |       3 |
| yelp2022                        | SGL, SGL, SGL                |        0.02747 |              0.005079  |        0.000187  |               1.689   |          1.032 |   0.8678 |       3 |
| gowalla                         | EASE, EASE, EASE             |        0.0844  |              0.01566   |        0.0001527 |               1.684   |          1.04  |   1.073  |       3 |
| Twitch-100k                     | ItemKNN, ItemKNN, RecVAE     |        0.01033 |              0.00251   |        0.0002049 |               1.413   |          1.033 |   1.234  |       3 |
| book-crossing                   | EASE, EASE, EASE             |        0.0554  |              0.01441   |        0.0002438 |               1.349   |          1.109 |   0.4444 |       3 |
| lastfm                          | SGL                          |        0.2336  |              0.06533   |        0.002373  |               1.274   |          1.2   |   0.5861 |       1 |
| yahoo-music                     | RecVAE, RecVAE, RecVAE       |        0.3452  |              0.1037    |        0.001654  |               1.203   |          1.205 |   2.032  |       3 |
| anime                           | EASE, EASE, EASE             |        0.3661  |              0.1105    |        0.002832  |               1.198   |          1.147 |   1.918  |       3 |
| GoodReads                       | EASE, EASE, EASE             |        0.2363  |              0.07431   |        0.0007334 |               1.157   |          1.146 |   1.088  |       3 |
| Amazon_Grocery_and_Gourmet_Food | EASE, EASE, EASE             |        0.0169  |              0.006439  |        0.0001731 |               0.965   |          1.032 |   0.7356 |       3 |
| Behance                         | EASE, EASE, EASE             |        0.0194  |              0.007468  |        0.0003057 |               0.9549  |          1.07  |   0.8165 |       3 |
| Amazon_Movies_and_TV            | EASE, EASE, EASE             |        0.02883 |              0.01138   |        0.0001713 |               0.9289  |          1.041 |   0.9553 |       3 |
| RentTheRunway                   | EASE                         |        0.0083  |              0.003698  |        0.001465  |               0.8085  |          1.107 |   0.1146 |       1 |
| RateBeer                        | EASE, EASE, EASE             |        0.0632  |              0.03191   |        0.001375  |               0.684   |          1.35  |   2.666  |       3 |
| netflix                         | EASE, EASE, EASE             |        0.09963 |              0.05116   |        0.0034    |               0.6664  |          1.203 |   2.419  |       3 |
| mind                            | RecVAE                       |        0.0248  |              0.01483   |        0.001728  |               0.5141  |          1.21  |   1.096  |       1 |
| BeerAdvocate                    | EASE, EASE, EASE             |        0.0417  |              0.02601   |        0.001163  |               0.4719  |          1.177 |   1.852  |       3 |
| ta-feng                         | EASE, EASE, EASE             |        0.06297 |              0.04206   |        0.000472  |               0.4035  |          1.065 |   1.021  |       3 |
| ml-1m                           | EASE, EASE, EASE             |        0.08207 |              0.06207   |        0.006174  |               0.2793  |          1.166 |   2.438  |       3 |
| foursquare_TKY                  | SGL                          |        0.186   |              0.1493    |        0.001102  |               0.2197  |          1.141 |   0.4437 |       1 |
| Food                            | MultiVAE, MultiDAE, MultiVAE |        0.0154  |              0.01321   |        0.0001995 |               0.153   |          1.085 |   0.2946 |       3 |
| tmall-buy                       | EASE, EASE, EASE             |        0.04567 |              0.04053   |        0.0001612 |               0.1195  |          1.032 |   0.8062 |       3 |
| Amazon_Electronics              | EASE, EASE, EASE             |        0.01083 |              0.01009   |        0.0001788 |               0.07104 |          1.041 |   0.8895 |       3 |
| steam                           | SpectralCF                   |        0.0638  |              0.0595    |        0.001186  |               0.06986 |          1.187 |   1.446  |       1 |

NDCG values are means over seeds; the target is the mean over seeds of the log ratio. Model metrics are stored by RecBole with 4 decimals; the references are exact.

## 4. Primary tests (H1, H2)

| hypothesis   | predictor                   | predicted_sign   |   n |    rho |   ci_lo |   ci_hi |     p |   p_holm | supported   |   partial_rho |   partial_ci_lo |   partial_ci_hi |   partial_p | adds_value   |
|:-------------|:----------------------------|:-----------------|----:|-------:|--------:|--------:|------:|---------:|:------------|--------------:|----------------:|----------------:|------------:|:-------------|
| H1           | RMSE_SC normalised (binary) | -                |  27 | -0.369 |  -0.709 |   0.047 | 0.058 |    0.117 | False       |        -0.327 |          -0.682 |           0.174 |       0.111 | False        |
| H2           | d_spec (binary)             | +                |  27 | -0.172 |  -0.532 |   0.233 | 0.391 |    0.391 | False       |        -0.114 |          -0.566 |           0.381 |       0.586 | False        |

Spearman across datasets, bootstrap 95% percentile CI over datasets (2,000 resamples), Holm over the two two-sided p. Partial: Spearman controlling for sparsity and mean interactions per user; "adds_value" = partial CI excludes 0 in the predicted direction.

## 5. Full correlation table (primary target)

| variable                        | kind     |   n |    rho |   ci_lo |   ci_hi |     p |
|:--------------------------------|:---------|----:|-------:|--------:|--------:|------:|
| RMSE_SC normalised (binary)     | ours     |  27 | -0.369 |  -0.709 |   0.047 | 0.058 |
| d_spec (binary)                 | ours     |  27 | -0.172 |  -0.532 |   0.233 | 0.391 |
| RMSE_SC raw (binary)            | ours     |  27 | -0.137 |  -0.465 |   0.277 | 0.494 |
| RMSE_SC normalised (ratings)    | ours     |  14 | -0.213 |  -0.771 |   0.484 | 0.464 |
| d_spec (ratings)                | ours     |  14 |  0.029 |  -0.581 |   0.651 | 0.923 |
| sparsity                        | baseline |  27 |  0.2   |  -0.225 |   0.59  | 0.318 |
| effective rank                  | baseline |  27 |  0.287 |  -0.08  |   0.597 | 0.147 |
| SVD RMSE                        | baseline |  27 |  0.238 |  -0.168 |   0.616 | 0.232 |
| mean interactions per user      | baseline |  27 | -0.024 |  -0.437 |   0.333 | 0.906 |
| popularity Gini                 | baseline |  27 | -0.513 |  -0.771 |  -0.136 | 0.006 |
| popularity entropy (normalised) | baseline |  27 |  0.538 |   0.156 |   0.796 | 0.004 |
| n_items                         | baseline |  27 |  0.299 |  -0.113 |   0.652 | 0.13  |
| n_users                         | baseline |  27 |  0.107 |  -0.305 |   0.541 | 0.594 |

## 6. Secondary analyses (exploratory)

| target                                                           | hypothesis          | predictor                    |   n |    rho |   ci_lo |   ci_hi |     p | ci_excludes_0_predicted   |   partial_rho |   partial_ci_lo |   partial_ci_hi |
|:-----------------------------------------------------------------|:--------------------|:-----------------------------|----:|-------:|--------:|--------:|------:|:--------------------------|--------------:|----------------:|----------------:|
| log(best/most-popular) P@10                                      | H1                  | RMSE_SC normalised (binary)  |  27 | -0.421 |  -0.717 |  -0.046 | 0.029 | True                      |        -0.369 |          -0.702 |           0.143 |
| log(best/most-popular) P@10                                      | H2                  | d_spec (binary)              |  27 | -0.212 |  -0.569 |   0.197 | 0.289 | False                     |        -0.124 |          -0.598 |           0.387 |
| log(best/most-popular) RECALL@10                                 | H1                  | RMSE_SC normalised (binary)  |  27 | -0.397 |  -0.708 |  -0     | 0.04  | True                      |        -0.38  |          -0.705 |           0.132 |
| log(best/most-popular) RECALL@10                                 | H2                  | d_spec (binary)              |  27 | -0.173 |  -0.538 |   0.24  | 0.389 | False                     |        -0.123 |          -0.625 |           0.402 |
| log(best/most-popular) MRR@10                                    | H1                  | RMSE_SC normalised (binary)  |  27 | -0.415 |  -0.752 |  -0.024 | 0.031 | True                      |        -0.305 |          -0.673 |           0.18  |
| log(best/most-popular) MRR@10                                    | H2                  | d_spec (binary)              |  27 | -0.196 |  -0.57  |   0.227 | 0.327 | False                     |        -0.074 |          -0.546 |           0.407 |
| log(best/most-popular) P@20                                      | H1                  | RMSE_SC normalised (binary)  |  27 | -0.455 |  -0.742 |  -0.087 | 0.017 | True                      |        -0.387 |          -0.714 |           0.126 |
| log(best/most-popular) P@20                                      | H2                  | d_spec (binary)              |  27 | -0.205 |  -0.566 |   0.221 | 0.305 | False                     |        -0.104 |          -0.58  |           0.371 |
| log(best/most-popular) RECALL@20                                 | H1                  | RMSE_SC normalised (binary)  |  27 | -0.388 |  -0.707 |   0.003 | 0.046 | False                     |        -0.386 |          -0.707 |           0.124 |
| log(best/most-popular) RECALL@20                                 | H2                  | d_spec (binary)              |  27 | -0.118 |  -0.489 |   0.273 | 0.558 | False                     |        -0.082 |          -0.57  |           0.419 |
| log(best/most-popular) NDCG@20                                   | H1                  | RMSE_SC normalised (binary)  |  27 | -0.378 |  -0.71  |   0.019 | 0.052 | False                     |        -0.344 |          -0.686 |           0.157 |
| log(best/most-popular) NDCG@20                                   | H2                  | d_spec (binary)              |  27 | -0.171 |  -0.536 |   0.241 | 0.394 | False                     |        -0.119 |          -0.594 |           0.386 |
| log(best/most-popular) MRR@20                                    | H1                  | RMSE_SC normalised (binary)  |  27 | -0.416 |  -0.751 |  -0.024 | 0.031 | True                      |        -0.31  |          -0.673 |           0.18  |
| log(best/most-popular) MRR@20                                    | H2                  | d_spec (binary)              |  27 | -0.186 |  -0.558 |   0.234 | 0.352 | False                     |        -0.072 |          -0.549 |           0.411 |
| log(best/random) NDCG@10                                         | H1                  | RMSE_SC normalised (binary)  |  27 | -0.354 |  -0.628 |   0.033 | 0.07  | False                     |         0.013 |          -0.422 |           0.404 |
| log(best/random) NDCG@10                                         | H2                  | d_spec (binary)              |  27 | -0.33  |  -0.696 |   0.112 | 0.092 | False                     |        -0.232 |          -0.61  |           0.223 |
| log(most-popular/random) NDCG@10                                 | H1                  | RMSE_SC normalised (binary)  |  27 | -0.056 |  -0.462 |   0.347 | 0.781 | False                     |         0.266 |          -0.314 |           0.615 |
| log(most-popular/random) NDCG@10                                 | H2                  | d_spec (binary)              |  27 | -0.107 |  -0.514 |   0.337 | 0.594 | False                     |        -0.049 |          -0.484 |           0.385 |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H1                  | RMSE_SC normalised (binary)  |  27 | -0.418 |  -0.74  |   0.006 | 0.03  | False                     |        -0.408 |          -0.727 |           0.104 |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H2                  | d_spec (binary)              |  27 | -0.148 |  -0.491 |   0.236 | 0.462 | False                     |        -0.094 |          -0.52  |           0.395 |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H1                  | RMSE_SC normalised (binary)  |  27 | -0.368 |  -0.698 |   0.037 | 0.059 | False                     |        -0.322 |          -0.675 |           0.187 |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H2                  | d_spec (binary)              |  27 | -0.174 |  -0.533 |   0.237 | 0.385 | False                     |        -0.115 |          -0.58  |           0.38  |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |  27 | -0.184 |  -0.605 |   0.247 | 0.357 | False                     |        -0.257 |          -0.637 |           0.242 |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |  27 | -0.004 |  -0.423 |   0.414 | 0.986 | False                     |        -0.051 |          -0.55  |           0.447 |
| best of family latent factor: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |  27 | -0.313 |  -0.668 |   0.117 | 0.112 | False                     |        -0.368 |          -0.69  |           0.135 |
| best of family latent factor: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |  27 | -0.046 |  -0.429 |   0.331 | 0.818 | False                     |        -0.032 |          -0.501 |           0.429 |
| best of family neural: log(model/most-popular) NDCG@10           | H1                  | RMSE_SC normalised (binary)  |  27 | -0.368 |  -0.698 |   0.037 | 0.059 | False                     |        -0.322 |          -0.675 |           0.187 |
| best of family neural: log(model/most-popular) NDCG@10           | H2                  | d_spec (binary)              |  27 | -0.174 |  -0.533 |   0.237 | 0.385 | False                     |        -0.115 |          -0.58  |           0.38  |
| best of family graph: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |  27 | -0.354 |  -0.692 |   0.077 | 0.07  | False                     |        -0.359 |          -0.69  |           0.147 |
| best of family graph: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |  27 | -0.171 |  -0.537 |   0.23  | 0.394 | False                     |        -0.114 |          -0.551 |           0.371 |
| best of family VAE: log(model/most-popular) NDCG@10              | H1                  | RMSE_SC normalised (binary)  |  27 | -0.251 |  -0.644 |   0.178 | 0.207 | False                     |        -0.258 |          -0.644 |           0.251 |
| best of family VAE: log(model/most-popular) NDCG@10              | H2                  | d_spec (binary)              |  27 | -0.07  |  -0.449 |   0.321 | 0.728 | False                     |        -0.057 |          -0.499 |           0.407 |
| best of family other: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |  27 | -0.329 |  -0.689 |   0.083 | 0.094 | False                     |        -0.351 |          -0.695 |           0.133 |
| best of family other: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |  27 | -0.064 |  -0.422 |   0.31  | 0.751 | False                     |        -0.055 |          -0.532 |           0.436 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC raw (binary)         |  27 | -0.137 |  -0.465 |   0.277 | 0.494 | False                     |        -0.533 |          -0.776 |          -0.094 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC normalised (ratings) |  14 | -0.213 |  -0.771 |   0.484 | 0.464 | False                     |        -0.154 |          -0.852 |           0.671 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | d_spec (ratings)             |  14 |  0.029 |  -0.581 |   0.651 | 0.923 | False                     |         0.007 |          -0.739 |           0.809 |

|rho| differences, ours minus baseline (primary target, paired bootstrap):

| ours                        | baseline                        |   n |   abs_rho_ours |   abs_rho_baseline |   diff |   ci_lo |   ci_hi |
|:----------------------------|:--------------------------------|----:|---------------:|-------------------:|-------:|--------:|--------:|
| RMSE_SC normalised (binary) | sparsity                        |  27 |          0.369 |              0.2   |  0.169 |  -0.163 |   0.423 |
| RMSE_SC normalised (binary) | effective rank                  |  27 |          0.369 |              0.287 |  0.082 |  -0.273 |   0.411 |
| RMSE_SC normalised (binary) | SVD RMSE                        |  27 |          0.369 |              0.238 |  0.131 |  -0.115 |   0.32  |
| RMSE_SC normalised (binary) | mean interactions per user      |  27 |          0.369 |              0.024 |  0.345 |  -0.21  |   0.567 |
| RMSE_SC normalised (binary) | popularity Gini                 |  27 |          0.369 |              0.513 | -0.144 |  -0.362 |   0.116 |
| RMSE_SC normalised (binary) | popularity entropy (normalised) |  27 |          0.369 |              0.538 | -0.169 |  -0.408 |   0.101 |
| RMSE_SC normalised (binary) | n_items                         |  27 |          0.369 |              0.299 |  0.07  |  -0.169 |   0.35  |
| RMSE_SC normalised (binary) | n_users                         |  27 |          0.369 |              0.107 |  0.261 |  -0.202 |   0.513 |
| d_spec (binary)             | sparsity                        |  27 |          0.172 |              0.2   | -0.027 |  -0.384 |   0.306 |
| d_spec (binary)             | effective rank                  |  27 |          0.172 |              0.287 | -0.115 |  -0.397 |   0.229 |
| d_spec (binary)             | SVD RMSE                        |  27 |          0.172 |              0.238 | -0.066 |  -0.409 |   0.268 |
| d_spec (binary)             | mean interactions per user      |  27 |          0.172 |              0.024 |  0.148 |  -0.299 |   0.416 |
| d_spec (binary)             | popularity Gini                 |  27 |          0.172 |              0.513 | -0.341 |  -0.577 |   0.07  |
| d_spec (binary)             | popularity entropy (normalised) |  27 |          0.172 |              0.538 | -0.366 |  -0.611 |   0.071 |
| d_spec (binary)             | n_items                         |  27 |          0.172 |              0.299 | -0.126 |  -0.405 |   0.23  |
| d_spec (binary)             | n_users                         |  27 |          0.172 |              0.107 |  0.065 |  -0.381 |   0.393 |
| RMSE_SC raw (binary)        | sparsity                        |  27 |          0.137 |              0.2   | -0.062 |  -0.465 |   0.342 |
| RMSE_SC raw (binary)        | effective rank                  |  27 |          0.137 |              0.287 | -0.15  |  -0.489 |   0.365 |
| RMSE_SC raw (binary)        | SVD RMSE                        |  27 |          0.137 |              0.238 | -0.101 |  -0.492 |   0.365 |
| RMSE_SC raw (binary)        | mean interactions per user      |  27 |          0.137 |              0.024 |  0.114 |  -0.26  |   0.269 |
| RMSE_SC raw (binary)        | popularity Gini                 |  27 |          0.137 |              0.513 | -0.375 |  -0.67  |   0.219 |
| RMSE_SC raw (binary)        | popularity entropy (normalised) |  27 |          0.137 |              0.538 | -0.4   |  -0.707 |   0.192 |
| RMSE_SC raw (binary)        | n_items                         |  27 |          0.137 |              0.299 | -0.161 |  -0.537 |   0.36  |
| RMSE_SC raw (binary)        | n_users                         |  27 |          0.137 |              0.107 |  0.03  |  -0.395 |   0.336 |

## 7. Stopping epochs and time per model

| model      | family        |   runs |   failed | best_epoch_median   |   epochs_run_median |   epochs_run_mean |   share_reaching_100_epochs |   seconds_median |   seconds_mean |   seconds_max |   gpu_hours_total |
|:-----------|:--------------|-------:|---------:|:--------------------|--------------------:|------------------:|----------------------------:|-----------------:|---------------:|--------------:|------------------:|
| ItemKNN    | neighbourhood |     69 |        0 | 1.00                |                   1 |              1    |                        0    |            45.55 |          67.79 |        354.33 |              1.3  |
| BPR        | latent factor |     69 |        0 | 51.00               |                  62 |             63.35 |                        0.22 |            84.04 |         105.66 |        575.29 |              2.03 |
| DMF        | latent factor |     69 |        0 | 20.00               |                  31 |             35.52 |                        0.01 |           107.99 |         144.58 |        756.53 |              2.77 |
| ENMF       | latent factor |     69 |        7 | 78.00               |                  89 |             78.68 |                        0.45 |           132.18 |         160.94 |       1042.77 |              2.78 |
| NeuMF      | neural        |     69 |        0 | 14.00               |                  25 |             33.13 |                        0    |           268.09 |         666.13 |       3144.6  |             12.77 |
| CDAE       | neural        |     69 |        0 | 30.00               |                  41 |             55.25 |                        0.3  |            42.38 |          87.53 |       1136.63 |              1.68 |
| EASE       | neural        |     69 |        0 |                     |                   0 |              0    |                        0    |           609.65 |         744.47 |       3041.71 |             14.27 |
| SpectralCF | graph         |     69 |        0 | 13.00               |                  24 |             36.3  |                        0.1  |           181.7  |         257.18 |       1228.64 |              4.93 |
| NGCF       | graph         |     69 |        0 | 56.00               |                  67 |             71.81 |                        0.26 |           405.11 |         424.27 |       1643.81 |              8.13 |
| LightGCN   | graph         |     69 |        0 | 99.00               |                 100 |             84.61 |                        0.61 |           311.82 |         319.52 |       1395.92 |              6.12 |
| SGL        | graph         |     69 |        0 | 90.00               |                 100 |             77.17 |                        0.51 |          1030.07 |         981.62 |       1708.44 |             18.81 |
| SimpleX    | graph         |     69 |        0 | 55.00               |                  66 |             63.86 |                        0.22 |            92.57 |         155.26 |       1313.24 |              2.98 |
| MultiDAE   | VAE           |     69 |        0 | 31.00               |                  42 |             53.38 |                        0.2  |            92.29 |          99.57 |        821.87 |              1.91 |
| MultiVAE   | VAE           |     69 |        0 | 23.00               |                  34 |             49.59 |                        0.16 |            81.03 |          95.5  |        739.67 |              1.83 |
| RecVAE     | VAE           |     69 |        0 | 24.00               |                  35 |             47.83 |                        0.09 |            93.72 |         141.15 |        708.15 |              2.71 |
| NCEPLRec   | other         |     69 |        0 | 100.00              |                 100 |            100    |                        1    |           268.08 |         384.74 |       1992.66 |              7.37 |

## 8. Figure 1

![Figure 1](analysis/figure1_extended.png)

PDF: analysis/figure1_extended.pdf
