# Experiment 1 study, Step 4 report (20 main datasets)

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

Final: 20 datasets, 54 instances (3 used in full, 1 seed; 17 with 3 seeds): Amazon_Books, Amazon_Grocery_and_Gourmet_Food, Amazon_Movies_and_TV, BeerAdvocate, Behance, DianPing, Food, GoodReads, RateBeer, RentTheRunway, Twitch-100k, anime, book-crossing, lastfm, ml-1m, netflix, pinterest, steam, yahoo-music, yelp2022.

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

Best-of model chosen per instance: {'EASE': 40, 'SGL': 4, 'RecVAE': 4, 'MultiVAE': 2, 'ItemKNN': 2, 'MultiDAE': 1, 'SpectralCF': 1}. Families covered by the best-of set: all six. No ties at the top of validation NDCG@10.

## 3. Per dataset (sorted by the primary target)

| dataset                         | best model (per seed)        |   best NDCG@10 |   most-popular NDCG@10 |   random NDCG@10 |   target log(best/MP) |   RMSE_SC norm |   d_spec |   seeds |
|:--------------------------------|:-----------------------------|---------------:|-----------------------:|-----------------:|----------------------:|---------------:|---------:|--------:|
| DianPing                        | EASE, EASE, EASE             |        0.01483 |              0.0004355 |        0.0001478 |               3.547   |          1.023 |   0.3348 |       3 |
| pinterest                       | EASE, EASE, EASE             |        0.05883 |              0.004984  |        0.0006272 |               2.471   |          1.024 |   1.325  |       3 |
| Amazon_Books                    | EASE, EASE, EASE             |        0.03613 |              0.00538   |        0.0001438 |               1.905   |          1.032 |   0.8165 |       3 |
| yelp2022                        | SGL, SGL, SGL                |        0.02747 |              0.005079  |        0.000187  |               1.689   |          1.032 |   0.8678 |       3 |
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
| BeerAdvocate                    | EASE, EASE, EASE             |        0.0417  |              0.02601   |        0.001163  |               0.4719  |          1.177 |   1.852  |       3 |
| ml-1m                           | EASE, EASE, EASE             |        0.08207 |              0.06207   |        0.006174  |               0.2793  |          1.166 |   2.438  |       3 |
| Food                            | MultiVAE, MultiDAE, MultiVAE |        0.0154  |              0.01321   |        0.0001995 |               0.153   |          1.085 |   0.2946 |       3 |
| steam                           | SpectralCF                   |        0.0638  |              0.0595    |        0.001186  |               0.06986 |          1.187 |   1.446  |       1 |

NDCG values are means over seeds; the target is the mean over seeds of the log ratio. Model metrics are stored by RecBole with 4 decimals; the references are exact.

## 4. Primary tests (H1, H2)

| hypothesis   | predictor                   | predicted_sign   |   n |    rho |   ci_lo |   ci_hi |     p |   p_holm | supported   |   partial_rho |   partial_ci_lo |   partial_ci_hi |   partial_p | adds_value   |
|:-------------|:----------------------------|:-----------------|----:|-------:|--------:|--------:|------:|---------:|:------------|--------------:|----------------:|----------------:|------------:|:-------------|
| H1           | RMSE_SC normalised (binary) | -                |  20 | -0.574 |  -0.873 |  -0.134 | 0.008 |    0.016 | True        |        -0.476 |          -0.852 |           0.167 |       0.046 | False        |
| H2           | d_spec (binary)             | +                |  20 | -0.286 |  -0.688 |   0.228 | 0.222 |    0.222 | False       |        -0.074 |          -0.643 |           0.524 |       0.769 | False        |

Spearman across datasets, bootstrap 95% percentile CI over datasets (2,000 resamples), Holm over the two two-sided p. Partial: Spearman controlling for sparsity and mean interactions per user; "adds_value" = partial CI excludes 0 in the predicted direction.

## 5. Full correlation table (primary target)

| variable                        | kind     |   n |    rho |   ci_lo |   ci_hi |     p |
|:--------------------------------|:---------|----:|-------:|--------:|--------:|------:|
| RMSE_SC normalised (binary)     | ours     |  20 | -0.574 |  -0.873 |  -0.134 | 0.008 |
| d_spec (binary)                 | ours     |  20 | -0.286 |  -0.688 |   0.228 | 0.222 |
| RMSE_SC raw (binary)            | ours     |  20 |  0.096 |  -0.371 |   0.593 | 0.686 |
| RMSE_SC normalised (ratings)    | ours     |  13 | -0.258 |  -0.79  |   0.474 | 0.394 |
| d_spec (ratings)                | ours     |  13 |  0.044 |  -0.625 |   0.727 | 0.887 |
| sparsity                        | baseline |  20 |  0.406 |  -0.03  |   0.735 | 0.076 |
| effective rank                  | baseline |  20 |  0.385 |  -0.086 |   0.748 | 0.094 |
| SVD RMSE                        | baseline |  20 |  0.511 |   0.084 |   0.801 | 0.021 |
| mean interactions per user      | baseline |  20 | -0.26  |  -0.661 |   0.185 | 0.268 |
| popularity Gini                 | baseline |  20 | -0.537 |  -0.867 |  -0.029 | 0.015 |
| popularity entropy (normalised) | baseline |  20 |  0.541 |   0.033 |   0.864 | 0.014 |
| n_items                         | baseline |  20 |  0.367 |  -0.161 |   0.749 | 0.112 |
| n_users                         | baseline |  20 |  0.314 |  -0.119 |   0.695 | 0.177 |

## 6. Secondary analyses (exploratory)

| target                                                           | hypothesis          | predictor                    |   n |    rho |   ci_lo |   ci_hi |     p | ci_excludes_0_predicted   |   partial_rho |   partial_ci_lo |   partial_ci_hi |
|:-----------------------------------------------------------------|:--------------------|:-----------------------------|----:|-------:|--------:|--------:|------:|:--------------------------|--------------:|----------------:|----------------:|
| log(best/most-popular) P@10                                      | H1                  | RMSE_SC normalised (binary)  |  20 | -0.58  |  -0.876 |  -0.149 | 0.007 | True                      |        -0.498 |          -0.847 |           0.101 |
| log(best/most-popular) P@10                                      | H2                  | d_spec (binary)              |  20 | -0.299 |  -0.71  |   0.224 | 0.2   | False                     |        -0.088 |          -0.66  |           0.509 |
| log(best/most-popular) RECALL@10                                 | H1                  | RMSE_SC normalised (binary)  |  20 | -0.567 |  -0.87  |  -0.127 | 0.009 | True                      |        -0.487 |          -0.858 |           0.135 |
| log(best/most-popular) RECALL@10                                 | H2                  | d_spec (binary)              |  20 | -0.308 |  -0.71  |   0.202 | 0.186 | False                     |        -0.123 |          -0.681 |           0.503 |
| log(best/most-popular) MRR@10                                    | H1                  | RMSE_SC normalised (binary)  |  20 | -0.681 |  -0.914 |  -0.297 | 0.001 | True                      |        -0.515 |          -0.867 |           0.043 |
| log(best/most-popular) MRR@10                                    | H2                  | d_spec (binary)              |  20 | -0.356 |  -0.759 |   0.156 | 0.123 | False                     |        -0.055 |          -0.648 |           0.544 |
| log(best/most-popular) P@20                                      | H1                  | RMSE_SC normalised (binary)  |  20 | -0.586 |  -0.861 |  -0.169 | 0.007 | True                      |        -0.522 |          -0.848 |           0.038 |
| log(best/most-popular) P@20                                      | H2                  | d_spec (binary)              |  20 | -0.242 |  -0.668 |   0.29  | 0.304 | False                     |        -0.027 |          -0.606 |           0.527 |
| log(best/most-popular) RECALL@20                                 | H1                  | RMSE_SC normalised (binary)  |  20 | -0.522 |  -0.848 |  -0.081 | 0.018 | True                      |        -0.502 |          -0.853 |           0.056 |
| log(best/most-popular) RECALL@20                                 | H2                  | d_spec (binary)              |  20 | -0.192 |  -0.657 |   0.314 | 0.416 | False                     |        -0.044 |          -0.629 |           0.537 |
| log(best/most-popular) NDCG@20                                   | H1                  | RMSE_SC normalised (binary)  |  20 | -0.585 |  -0.878 |  -0.163 | 0.007 | True                      |        -0.513 |          -0.86  |           0.069 |
| log(best/most-popular) NDCG@20                                   | H2                  | d_spec (binary)              |  20 | -0.299 |  -0.705 |   0.207 | 0.2   | False                     |        -0.111 |          -0.666 |           0.488 |
| log(best/most-popular) MRR@20                                    | H1                  | RMSE_SC normalised (binary)  |  20 | -0.681 |  -0.914 |  -0.297 | 0.001 | True                      |        -0.515 |          -0.867 |           0.043 |
| log(best/most-popular) MRR@20                                    | H2                  | d_spec (binary)              |  20 | -0.356 |  -0.759 |   0.156 | 0.123 | False                     |        -0.055 |          -0.648 |           0.544 |
| log(best/random) NDCG@10                                         | H1                  | RMSE_SC normalised (binary)  |  20 | -0.277 |  -0.615 |   0.199 | 0.238 | False                     |         0.045 |          -0.42  |           0.549 |
| log(best/random) NDCG@10                                         | H2                  | d_spec (binary)              |  20 | -0.242 |  -0.695 |   0.307 | 0.304 | False                     |        -0.08  |          -0.578 |           0.461 |
| log(most-popular/random) NDCG@10                                 | H1                  | RMSE_SC normalised (binary)  |  20 |  0.188 |  -0.292 |   0.601 | 0.427 | False                     |         0.5   |          -0.02  |           0.799 |
| log(most-popular/random) NDCG@10                                 | H2                  | d_spec (binary)              |  20 | -0.05  |  -0.544 |   0.48  | 0.835 | False                     |        -0.02  |          -0.574 |           0.513 |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H1                  | RMSE_SC normalised (binary)  |  20 | -0.592 |  -0.891 |  -0.126 | 0.006 | True                      |        -0.504 |          -0.878 |           0.163 |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H2                  | d_spec (binary)              |  20 | -0.2   |  -0.646 |   0.354 | 0.398 | False                     |         0.066 |          -0.524 |           0.634 |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H1                  | RMSE_SC normalised (binary)  |  20 | -0.567 |  -0.86  |  -0.125 | 0.009 | True                      |        -0.467 |          -0.841 |           0.187 |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H2                  | d_spec (binary)              |  20 | -0.298 |  -0.697 |   0.214 | 0.202 | False                     |        -0.097 |          -0.657 |           0.516 |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |  20 | -0.332 |  -0.77  |   0.174 | 0.152 | False                     |        -0.38  |          -0.786 |           0.246 |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |  20 | -0.084 |  -0.589 |   0.404 | 0.724 | False                     |        -0.036 |          -0.609 |           0.529 |
| best of family latent factor: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |  20 | -0.501 |  -0.834 |  -0.004 | 0.025 | True                      |        -0.496 |          -0.856 |           0.154 |
| best of family latent factor: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |  20 | -0.101 |  -0.587 |   0.436 | 0.673 | False                     |         0.084 |          -0.552 |           0.635 |
| best of family neural: log(model/most-popular) NDCG@10           | H1                  | RMSE_SC normalised (binary)  |  20 | -0.567 |  -0.86  |  -0.125 | 0.009 | True                      |        -0.467 |          -0.841 |           0.187 |
| best of family neural: log(model/most-popular) NDCG@10           | H2                  | d_spec (binary)              |  20 | -0.298 |  -0.697 |   0.214 | 0.202 | False                     |        -0.097 |          -0.657 |           0.516 |
| best of family graph: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |  20 | -0.597 |  -0.888 |  -0.135 | 0.005 | True                      |        -0.507 |          -0.866 |           0.173 |
| best of family graph: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |  20 | -0.302 |  -0.703 |   0.196 | 0.195 | False                     |        -0.059 |          -0.627 |           0.568 |
| best of family VAE: log(model/most-popular) NDCG@10              | H1                  | RMSE_SC normalised (binary)  |  20 | -0.456 |  -0.819 |   0.058 | 0.043 | False                     |        -0.455 |          -0.833 |           0.17  |
| best of family VAE: log(model/most-popular) NDCG@10              | H2                  | d_spec (binary)              |  20 | -0.117 |  -0.585 |   0.407 | 0.622 | False                     |         0.018 |          -0.559 |           0.57  |
| best of family other: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |  20 | -0.474 |  -0.828 |  -0.004 | 0.035 | True                      |        -0.505 |          -0.853 |           0.086 |
| best of family other: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |  20 | -0.105 |  -0.558 |   0.394 | 0.659 | False                     |         0.018 |          -0.569 |           0.532 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC raw (binary)         |  20 |  0.096 |  -0.371 |   0.593 | 0.686 | False                     |        -0.528 |          -0.797 |           0.083 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC normalised (ratings) |  13 | -0.258 |  -0.79  |   0.474 | 0.394 | False                     |         0.145 |          -0.746 |           0.805 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | d_spec (ratings)             |  13 |  0.044 |  -0.625 |   0.727 | 0.887 | False                     |         0.278 |          -0.65  |           0.944 |

|rho| differences, ours minus baseline (primary target, paired bootstrap):

| ours                        | baseline                        |   n |   abs_rho_ours |   abs_rho_baseline |   diff |   ci_lo |   ci_hi |
|:----------------------------|:--------------------------------|----:|---------------:|-------------------:|-------:|--------:|--------:|
| RMSE_SC normalised (binary) | sparsity                        |  20 |          0.574 |              0.406 |  0.168 |  -0.136 |   0.482 |
| RMSE_SC normalised (binary) | effective rank                  |  20 |          0.574 |              0.385 |  0.189 |  -0.148 |   0.509 |
| RMSE_SC normalised (binary) | SVD RMSE                        |  20 |          0.574 |              0.511 |  0.063 |  -0.182 |   0.288 |
| RMSE_SC normalised (binary) | mean interactions per user      |  20 |          0.574 |              0.26  |  0.314 |  -0.155 |   0.705 |
| RMSE_SC normalised (binary) | popularity Gini                 |  20 |          0.574 |              0.537 |  0.038 |  -0.244 |   0.311 |
| RMSE_SC normalised (binary) | popularity entropy (normalised) |  20 |          0.574 |              0.541 |  0.033 |  -0.232 |   0.296 |
| RMSE_SC normalised (binary) | n_items                         |  20 |          0.574 |              0.367 |  0.208 |  -0.172 |   0.574 |
| RMSE_SC normalised (binary) | n_users                         |  20 |          0.574 |              0.314 |  0.26  |  -0.136 |   0.612 |
| d_spec (binary)             | sparsity                        |  20 |          0.286 |              0.406 | -0.12  |  -0.444 |   0.296 |
| d_spec (binary)             | effective rank                  |  20 |          0.286 |              0.385 | -0.099 |  -0.324 |   0.211 |
| d_spec (binary)             | SVD RMSE                        |  20 |          0.286 |              0.511 | -0.226 |  -0.542 |   0.168 |
| d_spec (binary)             | mean interactions per user      |  20 |          0.286 |              0.26  |  0.026 |  -0.39  |   0.458 |
| d_spec (binary)             | popularity Gini                 |  20 |          0.286 |              0.537 | -0.251 |  -0.578 |   0.158 |
| d_spec (binary)             | popularity entropy (normalised) |  20 |          0.286 |              0.541 | -0.256 |  -0.589 |   0.193 |
| d_spec (binary)             | n_items                         |  20 |          0.286 |              0.367 | -0.081 |  -0.444 |   0.303 |
| d_spec (binary)             | n_users                         |  20 |          0.286 |              0.314 | -0.029 |  -0.483 |   0.47  |
| RMSE_SC raw (binary)        | sparsity                        |  20 |          0.096 |              0.406 | -0.31  |  -0.541 |   0.266 |
| RMSE_SC raw (binary)        | effective rank                  |  20 |          0.096 |              0.385 | -0.289 |  -0.489 |   0.262 |
| RMSE_SC raw (binary)        | SVD RMSE                        |  20 |          0.096 |              0.511 | -0.415 |  -0.606 |   0.191 |
| RMSE_SC raw (binary)        | mean interactions per user      |  20 |          0.096 |              0.26  | -0.164 |  -0.343 |   0.258 |
| RMSE_SC raw (binary)        | popularity Gini                 |  20 |          0.096 |              0.537 | -0.441 |  -0.727 |   0.17  |
| RMSE_SC raw (binary)        | popularity entropy (normalised) |  20 |          0.096 |              0.541 | -0.445 |  -0.745 |   0.179 |
| RMSE_SC raw (binary)        | n_items                         |  20 |          0.096 |              0.367 | -0.271 |  -0.592 |   0.266 |
| RMSE_SC raw (binary)        | n_users                         |  20 |          0.096 |              0.314 | -0.218 |  -0.451 |   0.287 |

## 7. Stopping epochs and time per model

| model      | family        |   runs |   failed | best_epoch_median   |   epochs_run_median |   epochs_run_mean |   share_reaching_100_epochs |   seconds_median |   seconds_mean |   seconds_max |   gpu_hours_total |
|:-----------|:--------------|-------:|---------:|:--------------------|--------------------:|------------------:|----------------------------:|-----------------:|---------------:|--------------:|------------------:|
| ItemKNN    | neighbourhood |     54 |        0 | 1.00                |                 1   |              1    |                        0    |            40.35 |          46.96 |        120.62 |              0.7  |
| BPR        | latent factor |     54 |        0 | 52.00               |                63   |             68.24 |                        0.26 |            81.11 |          91.77 |        245.15 |              1.38 |
| DMF        | latent factor |     54 |        0 | 21.00               |                32   |             37.67 |                        0.02 |            95.63 |         129.78 |        409.8  |              1.95 |
| ENMF       | latent factor |     54 |        7 | 94.00               |               100   |             83.45 |                        0.51 |            91.97 |         138.26 |        470.5  |              1.81 |
| NeuMF      | neural        |     54 |        0 | 14.00               |                25   |             33.56 |                        0    |           206.71 |         604.45 |       3144.6  |              9.07 |
| CDAE       | neural        |     54 |        0 | 26.50               |                37.5 |             55.52 |                        0.3  |            36.24 |          58.55 |        269.7  |              0.88 |
| EASE       | neural        |     54 |        0 |                     |                 0   |              0    |                        0    |           463.02 |         626.28 |       2269.15 |              9.39 |
| SpectralCF | graph         |     54 |        0 | 12.50               |                23.5 |             39.37 |                        0.13 |           177.99 |         249.32 |        789.64 |              3.74 |
| NGCF       | graph         |     54 |        0 | 56.50               |                67.5 |             71.43 |                        0.24 |           383.83 |         390.15 |        785.59 |              5.85 |
| LightGCN   | graph         |     54 |        0 | 100.00              |               100   |             88.46 |                        0.67 |           309    |         300.51 |        537.69 |              4.51 |
| SGL        | graph         |     54 |        0 | 93.00               |               100   |             82.09 |                        0.57 |          1109.62 |        1018.92 |       1708.44 |             15.28 |
| SimpleX    | graph         |     54 |        0 | 55.50               |                66.5 |             64.52 |                        0.19 |            88.04 |         125.77 |        326.69 |              1.89 |
| MultiDAE   | VAE           |     54 |        0 | 37.00               |                48   |             58.83 |                        0.26 |            66.04 |          81.81 |        331.91 |              1.23 |
| MultiVAE   | VAE           |     54 |        0 | 32.50               |                43.5 |             54.24 |                        0.2  |            64.19 |          77.14 |        243.47 |              1.16 |
| RecVAE     | VAE           |     54 |        0 | 28.00               |                39   |             52.85 |                        0.11 |            80.77 |         115.56 |        374.02 |              1.73 |
| NCEPLRec   | other         |     54 |        0 | 100.00              |               100   |            100    |                        1    |           202.39 |         305.22 |        886.72 |              4.58 |

## 8. Figure 1

![Figure 1](analysis/figure1_main.png)

PDF: analysis/figure1_main.pdf
