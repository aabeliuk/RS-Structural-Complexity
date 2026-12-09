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

Final: 30 datasets, 78 instances (6 used in full, 1 seed; 24 with 3 seeds): Alibaba-iFashion, Amazon_Books, Amazon_Clothing_Shoes_and_Jewelry, Amazon_Electronics, Amazon_Grocery_and_Gourmet_Food, Amazon_Movies_and_TV, BeerAdvocate, Behance, DianPing, Food, GoodReads, KGRec-music, RateBeer, RentTheRunway, Twitch-100k, anime, book-crossing, foursquare_TKY, gowalla, lastfm, mind, ml-1m, netflix, pinterest, retailrocket-view, steam, ta-feng, tmall-buy, yahoo-music, yelp2022.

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

Best-of model chosen per instance: {'EASE': 59, 'SGL': 5, 'RecVAE': 5, 'MultiVAE': 2, 'ItemKNN': 2, 'SpectralCF': 2, 'MultiDAE': 1, 'LightGCN': 1, 'CDAE': 1}. Families covered by the best-of set: all six. No ties at the top of validation NDCG@10.

## 3. Per dataset (sorted by the primary target)

| dataset                           | best model (per seed)        |   best NDCG@10 |   most-popular NDCG@10 |   random NDCG@10 |   target log(best/MP) |   RMSE_SC norm |   d_spec |   seeds |
|:----------------------------------|:-----------------------------|---------------:|-----------------------:|-----------------:|----------------------:|---------------:|---------:|--------:|
| DianPing                          | EASE, EASE, EASE             |        0.01483 |              0.0004355 |        0.0001478 |              3.547    |          1.023 |   0.3348 |       3 |
| retailrocket-view                 | EASE                         |        0.1265  |              0.005451  |        0.0002709 |              3.145    |          1.09  |   0.2423 |       1 |
| pinterest                         | EASE, EASE, EASE             |        0.05883 |              0.004984  |        0.0006272 |              2.471    |          1.024 |   1.325  |       3 |
| KGRec-music                       | EASE, EASE, EASE             |        0.3642  |              0.03677   |        0.001749  |              2.293    |          1.062 |   2.13   |       3 |
| Alibaba-iFashion                  | EASE, EASE, EASE             |        0.0198  |              0.002354  |        0.0001344 |              2.131    |          1.019 |   0.1132 |       3 |
| Amazon_Books                      | EASE, EASE, EASE             |        0.03613 |              0.00538   |        0.0001438 |              1.905    |          1.032 |   0.8165 |       3 |
| yelp2022                          | SGL, SGL, SGL                |        0.02747 |              0.005079  |        0.000187  |              1.689    |          1.032 |   0.8678 |       3 |
| gowalla                           | EASE, EASE, EASE             |        0.0844  |              0.01566   |        0.0001527 |              1.684    |          1.04  |   1.073  |       3 |
| Twitch-100k                       | ItemKNN, ItemKNN, RecVAE     |        0.01033 |              0.00251   |        0.0002049 |              1.413    |          1.033 |   1.234  |       3 |
| book-crossing                     | EASE, EASE, EASE             |        0.0554  |              0.01441   |        0.0002438 |              1.349    |          1.109 |   0.4444 |       3 |
| lastfm                            | SGL                          |        0.2336  |              0.06533   |        0.002373  |              1.274    |          1.2   |   0.5861 |       1 |
| yahoo-music                       | RecVAE, RecVAE, RecVAE       |        0.3452  |              0.1037    |        0.001654  |              1.203    |          1.205 |   2.032  |       3 |
| anime                             | EASE, EASE, EASE             |        0.3661  |              0.1105    |        0.002832  |              1.198    |          1.147 |   1.918  |       3 |
| GoodReads                         | EASE, EASE, EASE             |        0.2363  |              0.07431   |        0.0007334 |              1.157    |          1.146 |   1.088  |       3 |
| Amazon_Grocery_and_Gourmet_Food   | EASE, EASE, EASE             |        0.0169  |              0.006439  |        0.0001731 |              0.965    |          1.032 |   0.7356 |       3 |
| Behance                           | EASE, EASE, EASE             |        0.0194  |              0.007468  |        0.0003057 |              0.9549   |          1.07  |   0.8165 |       3 |
| Amazon_Movies_and_TV              | EASE, EASE, EASE             |        0.02883 |              0.01138   |        0.0001713 |              0.9289   |          1.041 |   0.9553 |       3 |
| RentTheRunway                     | EASE                         |        0.0083  |              0.003698  |        0.001465  |              0.8085   |          1.107 |   0.1146 |       1 |
| RateBeer                          | EASE, EASE, EASE             |        0.0632  |              0.03191   |        0.001375  |              0.684    |          1.35  |   2.666  |       3 |
| netflix                           | EASE, EASE, EASE             |        0.09963 |              0.05116   |        0.0034    |              0.6664   |          1.203 |   2.419  |       3 |
| mind                              | RecVAE                       |        0.0248  |              0.01483   |        0.001728  |              0.5141   |          1.21  |   1.096  |       1 |
| BeerAdvocate                      | EASE, EASE, EASE             |        0.0417  |              0.02601   |        0.001163  |              0.4719   |          1.177 |   1.852  |       3 |
| ta-feng                           | EASE, EASE, EASE             |        0.06297 |              0.04206   |        0.000472  |              0.4035   |          1.065 |   1.021  |       3 |
| ml-1m                             | EASE, EASE, EASE             |        0.08207 |              0.06207   |        0.006174  |              0.2793   |          1.166 |   2.438  |       3 |
| foursquare_TKY                    | SGL                          |        0.186   |              0.1493    |        0.001102  |              0.2197   |          1.141 |   0.4437 |       1 |
| Food                              | MultiVAE, MultiDAE, MultiVAE |        0.0154  |              0.01321   |        0.0001995 |              0.153    |          1.085 |   0.2946 |       3 |
| tmall-buy                         | EASE, EASE, EASE             |        0.04567 |              0.04053   |        0.0001612 |              0.1195   |          1.032 |   0.8062 |       3 |
| Amazon_Electronics                | EASE, EASE, EASE             |        0.01083 |              0.01009   |        0.0001788 |              0.07104  |          1.041 |   0.8895 |       3 |
| steam                             | SpectralCF                   |        0.0638  |              0.0595    |        0.001186  |              0.06986  |          1.187 |   1.446  |       1 |
| Amazon_Clothing_Shoes_and_Jewelry | LightGCN, CDAE, SpectralCF   |        0.01693 |              0.01683   |        0.0001516 |              0.006295 |          1.022 |   0.5367 |       3 |

NDCG values are means over seeds; the target is the mean over seeds of the log ratio. Model metrics are stored by RecBole with 4 decimals; the references are exact.

## 4. Primary tests (H1, H2)

| hypothesis   | predictor                   | predicted_sign   |   n |    rho |   ci_lo |   ci_hi |     p |   p_holm | supported   |   partial_rho |   partial_ci_lo |   partial_ci_hi |   partial_p | adds_value   |
|:-------------|:----------------------------|:-----------------|----:|-------:|--------:|--------:|------:|---------:|:------------|--------------:|----------------:|----------------:|------------:|:-------------|
| H1           | RMSE_SC normalised (binary) | -                |  30 | -0.305 |  -0.646 |   0.104 | 0.102 |    0.204 | False       |        -0.396 |          -0.725 |           0.005 |       0.037 | False        |
| H2           | d_spec (binary)             | +                |  30 | -0.114 |  -0.479 |   0.276 | 0.548 |    0.548 | False       |        -0.141 |          -0.546 |           0.292 |       0.473 | False        |

Spearman across datasets, bootstrap 95% percentile CI over datasets (2,000 resamples), Holm over the two two-sided p. Partial: Spearman controlling for sparsity and mean interactions per user; "adds_value" = partial CI excludes 0 in the predicted direction.

## 5. Full correlation table (primary target)

| variable                        | kind     |   n |    rho |   ci_lo |   ci_hi |     p |
|:--------------------------------|:---------|----:|-------:|--------:|--------:|------:|
| RMSE_SC normalised (binary)     | ours     |  30 | -0.305 |  -0.646 |   0.104 | 0.102 |
| d_spec (binary)                 | ours     |  30 | -0.114 |  -0.479 |   0.276 | 0.548 |
| RMSE_SC raw (binary)            | ours     |  30 | -0.176 |  -0.527 |   0.224 | 0.354 |
| RMSE_SC normalised (ratings)    | ours     |  15 | -0.036 |  -0.642 |   0.609 | 0.899 |
| d_spec (ratings)                | ours     |  15 |  0.136 |  -0.447 |   0.684 | 0.63  |
| sparsity                        | baseline |  30 |  0.045 |  -0.377 |   0.457 | 0.813 |
| effective rank                  | baseline |  30 |  0.277 |  -0.089 |   0.555 | 0.139 |
| SVD RMSE                        | baseline |  30 |  0.144 |  -0.265 |   0.512 | 0.447 |
| mean interactions per user      | baseline |  30 |  0.103 |  -0.312 |   0.472 | 0.588 |
| popularity Gini                 | baseline |  30 | -0.451 |  -0.734 |  -0.056 | 0.012 |
| popularity entropy (normalised) | baseline |  30 |  0.495 |   0.1   |   0.768 | 0.005 |
| n_items                         | baseline |  30 |  0.229 |  -0.18  |   0.57  | 0.224 |
| n_users                         | baseline |  30 | -0.014 |  -0.418 |   0.41  | 0.941 |

## 6. Secondary analyses (exploratory)

| target                                                           | hypothesis          | predictor                    |   n |    rho |   ci_lo |   ci_hi |     p | ci_excludes_0_predicted   |   partial_rho |   partial_ci_lo |   partial_ci_hi |
|:-----------------------------------------------------------------|:--------------------|:-----------------------------|----:|-------:|--------:|--------:|------:|:--------------------------|--------------:|----------------:|----------------:|
| log(best/most-popular) P@10                                      | H1                  | RMSE_SC normalised (binary)  |  30 | -0.352 |  -0.668 |   0.016 | 0.056 | False                     |        -0.428 |          -0.74  |          -0.028 |
| log(best/most-popular) P@10                                      | H2                  | d_spec (binary)              |  30 | -0.14  |  -0.495 |   0.248 | 0.461 | False                     |        -0.133 |          -0.557 |           0.303 |
| log(best/most-popular) RECALL@10                                 | H1                  | RMSE_SC normalised (binary)  |  30 | -0.329 |  -0.657 |   0.046 | 0.075 | False                     |        -0.438 |          -0.753 |          -0.053 |
| log(best/most-popular) RECALL@10                                 | H2                  | d_spec (binary)              |  30 | -0.117 |  -0.478 |   0.276 | 0.539 | False                     |        -0.15  |          -0.581 |           0.311 |
| log(best/most-popular) MRR@10                                    | H1                  | RMSE_SC normalised (binary)  |  30 | -0.35  |  -0.697 |   0.059 | 0.058 | False                     |        -0.373 |          -0.71  |           0.012 |
| log(best/most-popular) MRR@10                                    | H2                  | d_spec (binary)              |  30 | -0.149 |  -0.506 |   0.239 | 0.432 | False                     |        -0.114 |          -0.533 |           0.31  |
| log(best/most-popular) P@20                                      | H1                  | RMSE_SC normalised (binary)  |  30 | -0.392 |  -0.679 |  -0.036 | 0.032 | True                      |        -0.455 |          -0.766 |          -0.064 |
| log(best/most-popular) P@20                                      | H2                  | d_spec (binary)              |  30 | -0.147 |  -0.497 |   0.242 | 0.437 | False                     |        -0.128 |          -0.552 |           0.289 |
| log(best/most-popular) RECALL@20                                 | H1                  | RMSE_SC normalised (binary)  |  30 | -0.333 |  -0.658 |   0.043 | 0.072 | False                     |        -0.452 |          -0.763 |          -0.073 |
| log(best/most-popular) RECALL@20                                 | H2                  | d_spec (binary)              |  30 | -0.079 |  -0.445 |   0.3   | 0.677 | False                     |        -0.119 |          -0.556 |           0.319 |
| log(best/most-popular) NDCG@20                                   | H1                  | RMSE_SC normalised (binary)  |  30 | -0.311 |  -0.651 |   0.079 | 0.094 | False                     |        -0.408 |          -0.73  |          -0.018 |
| log(best/most-popular) NDCG@20                                   | H2                  | d_spec (binary)              |  30 | -0.113 |  -0.479 |   0.276 | 0.553 | False                     |        -0.144 |          -0.565 |           0.293 |
| log(best/most-popular) MRR@20                                    | H1                  | RMSE_SC normalised (binary)  |  30 | -0.35  |  -0.698 |   0.059 | 0.058 | False                     |        -0.377 |          -0.718 |           0.012 |
| log(best/most-popular) MRR@20                                    | H2                  | d_spec (binary)              |  30 | -0.141 |  -0.5   |   0.248 | 0.458 | False                     |        -0.112 |          -0.536 |           0.315 |
| log(best/random) NDCG@10                                         | H1                  | RMSE_SC normalised (binary)  |  30 | -0.332 |  -0.606 |   0.024 | 0.073 | False                     |        -0.064 |          -0.477 |           0.322 |
| log(best/random) NDCG@10                                         | H2                  | d_spec (binary)              |  30 | -0.277 |  -0.629 |   0.11  | 0.138 | False                     |        -0.173 |          -0.539 |           0.205 |
| log(most-popular/random) NDCG@10                                 | H1                  | RMSE_SC normalised (binary)  |  30 | -0.063 |  -0.439 |   0.322 | 0.739 | False                     |         0.306 |          -0.157 |           0.603 |
| log(most-popular/random) NDCG@10                                 | H2                  | d_spec (binary)              |  30 | -0.12  |  -0.524 |   0.27  | 0.526 | False                     |         0.021 |          -0.422 |           0.419 |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H1                  | RMSE_SC normalised (binary)  |  30 | -0.366 |  -0.691 |   0.036 | 0.047 | False                     |        -0.425 |          -0.731 |          -0.034 |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H2                  | d_spec (binary)              |  30 | -0.123 |  -0.457 |   0.24  | 0.516 | False                     |        -0.123 |          -0.507 |           0.317 |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H1                  | RMSE_SC normalised (binary)  |  30 | -0.304 |  -0.642 |   0.098 | 0.103 | False                     |        -0.393 |          -0.721 |           0.005 |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H2                  | d_spec (binary)              |  30 | -0.115 |  -0.483 |   0.276 | 0.543 | False                     |        -0.142 |          -0.551 |           0.294 |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |  30 | -0.157 |  -0.54  |   0.256 | 0.408 | False                     |        -0.334 |          -0.684 |           0.085 |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |  30 |  0.028 |  -0.359 |   0.41  | 0.882 | False                     |        -0.081 |          -0.529 |           0.367 |
| best of family latent factor: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |  30 | -0.232 |  -0.578 |   0.166 | 0.217 | False                     |        -0.365 |          -0.681 |           0.028 |
| best of family latent factor: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |  30 |  0.015 |  -0.331 |   0.362 | 0.936 | False                     |        -0.031 |          -0.447 |           0.379 |
| best of family neural: log(model/most-popular) NDCG@10           | H1                  | RMSE_SC normalised (binary)  |  30 | -0.304 |  -0.642 |   0.098 | 0.103 | False                     |        -0.393 |          -0.721 |           0.005 |
| best of family neural: log(model/most-popular) NDCG@10           | H2                  | d_spec (binary)              |  30 | -0.115 |  -0.483 |   0.276 | 0.543 | False                     |        -0.142 |          -0.551 |           0.294 |
| best of family graph: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |  30 | -0.307 |  -0.657 |   0.109 | 0.099 | False                     |        -0.397 |          -0.714 |          -0.002 |
| best of family graph: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |  30 | -0.142 |  -0.498 |   0.233 | 0.455 | False                     |        -0.155 |          -0.542 |           0.267 |
| best of family VAE: log(model/most-popular) NDCG@10              | H1                  | RMSE_SC normalised (binary)  |  30 | -0.181 |  -0.536 |   0.214 | 0.338 | False                     |        -0.306 |          -0.646 |           0.121 |
| best of family VAE: log(model/most-popular) NDCG@10              | H2                  | d_spec (binary)              |  30 |  0.004 |  -0.347 |   0.364 | 0.982 | False                     |        -0.055 |          -0.441 |           0.337 |
| best of family other: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |  30 | -0.284 |  -0.633 |   0.111 | 0.129 | False                     |        -0.424 |          -0.739 |          -0.034 |
| best of family other: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |  30 | -0.038 |  -0.405 |   0.341 | 0.844 | False                     |        -0.101 |          -0.516 |           0.334 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC raw (binary)         |  30 | -0.176 |  -0.527 |   0.224 | 0.354 | False                     |        -0.282 |          -0.643 |           0.139 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC normalised (ratings) |  15 | -0.036 |  -0.642 |   0.609 | 0.899 | False                     |        -0.139 |          -0.774 |           0.653 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | d_spec (ratings)             |  15 |  0.136 |  -0.447 |   0.684 | 0.63  | False                     |        -0.008 |          -0.67  |           0.757 |

|rho| differences, ours minus baseline (primary target, paired bootstrap):

| ours                        | baseline                        |   n |   abs_rho_ours |   abs_rho_baseline |   diff |   ci_lo |   ci_hi |
|:----------------------------|:--------------------------------|----:|---------------:|-------------------:|-------:|--------:|--------:|
| RMSE_SC normalised (binary) | sparsity                        |  30 |          0.305 |              0.045 |  0.259 |  -0.278 |   0.457 |
| RMSE_SC normalised (binary) | effective rank                  |  30 |          0.305 |              0.277 |  0.028 |  -0.266 |   0.372 |
| RMSE_SC normalised (binary) | SVD RMSE                        |  30 |          0.305 |              0.144 |  0.16  |  -0.175 |   0.326 |
| RMSE_SC normalised (binary) | mean interactions per user      |  30 |          0.305 |              0.103 |  0.202 |  -0.365 |   0.538 |
| RMSE_SC normalised (binary) | popularity Gini                 |  30 |          0.305 |              0.451 | -0.146 |  -0.359 |   0.123 |
| RMSE_SC normalised (binary) | popularity entropy (normalised) |  30 |          0.305 |              0.495 | -0.19  |  -0.409 |   0.076 |
| RMSE_SC normalised (binary) | n_items                         |  30 |          0.305 |              0.229 |  0.076 |  -0.178 |   0.332 |
| RMSE_SC normalised (binary) | n_users                         |  30 |          0.305 |              0.014 |  0.291 |  -0.312 |   0.5   |
| d_spec (binary)             | sparsity                        |  30 |          0.114 |              0.045 |  0.069 |  -0.302 |   0.288 |
| d_spec (binary)             | effective rank                  |  30 |          0.114 |              0.277 | -0.162 |  -0.36  |   0.203 |
| d_spec (binary)             | SVD RMSE                        |  30 |          0.114 |              0.144 | -0.03  |  -0.306 |   0.247 |
| d_spec (binary)             | mean interactions per user      |  30 |          0.114 |              0.103 |  0.011 |  -0.381 |   0.365 |
| d_spec (binary)             | popularity Gini                 |  30 |          0.114 |              0.451 | -0.337 |  -0.539 |   0.113 |
| d_spec (binary)             | popularity entropy (normalised) |  30 |          0.114 |              0.495 | -0.381 |  -0.589 |   0.066 |
| d_spec (binary)             | n_items                         |  30 |          0.114 |              0.229 | -0.115 |  -0.365 |   0.225 |
| d_spec (binary)             | n_users                         |  30 |          0.114 |              0.014 |  0.1   |  -0.346 |   0.35  |
| RMSE_SC raw (binary)        | sparsity                        |  30 |          0.176 |              0.045 |  0.13  |  -0.326 |   0.35  |
| RMSE_SC raw (binary)        | effective rank                  |  30 |          0.176 |              0.277 | -0.101 |  -0.453 |   0.426 |
| RMSE_SC raw (binary)        | SVD RMSE                        |  30 |          0.176 |              0.144 |  0.031 |  -0.394 |   0.396 |
| RMSE_SC raw (binary)        | mean interactions per user      |  30 |          0.176 |              0.103 |  0.073 |  -0.166 |   0.22  |
| RMSE_SC raw (binary)        | popularity Gini                 |  30 |          0.176 |              0.451 | -0.275 |  -0.627 |   0.354 |
| RMSE_SC raw (binary)        | popularity entropy (normalised) |  30 |          0.176 |              0.495 | -0.319 |  -0.661 |   0.301 |
| RMSE_SC raw (binary)        | n_items                         |  30 |          0.176 |              0.229 | -0.053 |  -0.467 |   0.433 |
| RMSE_SC raw (binary)        | n_users                         |  30 |          0.176 |              0.014 |  0.162 |  -0.271 |   0.31  |

## 7. Stopping epochs and time per model

| model      | family        |   runs |   failed | best_epoch_median   |   epochs_run_median |   epochs_run_mean |   share_reaching_100_epochs |   seconds_median |   seconds_mean |   seconds_max |   gpu_hours_total |
|:-----------|:--------------|-------:|---------:|:--------------------|--------------------:|------------------:|----------------------------:|-----------------:|---------------:|--------------:|------------------:|
| ItemKNN    | neighbourhood |     78 |        0 | 1.00                |                 1   |              1    |                        0    |            46.52 |          70.07 |        354.33 |              1.52 |
| BPR        | latent factor |     78 |        0 | 50.50               |                61.5 |             61.47 |                        0.19 |            83.24 |         103.23 |        575.29 |              2.24 |
| DMF        | latent factor |     78 |        0 | 20.50               |                31.5 |             35.35 |                        0.01 |           116.46 |         144.57 |        756.53 |              3.13 |
| ENMF       | latent factor |     78 |        7 | 79.00               |                90   |             78.07 |                        0.46 |           135.8  |         160.3  |       1042.77 |              3.17 |
| NeuMF      | neural        |     78 |        0 | 14.00               |                25   |             31.92 |                        0    |           281.31 |         652.56 |       3144.6  |             14.14 |
| CDAE       | neural        |     78 |        0 | 32.00               |                43   |             56.83 |                        0.32 |            55.98 |          94.44 |       1136.63 |              2.05 |
| EASE       | neural        |     78 |        0 |                     |                 0   |              0    |                        0    |           799.5  |         864.04 |       4567.3  |             18.72 |
| SpectralCF | graph         |     78 |        0 | 13.00               |                24   |             36.06 |                        0.1  |           187.34 |         261.28 |       1228.64 |              5.66 |
| NGCF       | graph         |     78 |        0 | 58.50               |                69.5 |             72.96 |                        0.27 |           407.99 |         441.36 |       1643.81 |              9.56 |
| LightGCN   | graph         |     78 |        0 | 99.00               |               100   |             83    |                        0.62 |           309    |         316.36 |       1395.92 |              6.85 |
| SGL        | graph         |     78 |        0 | 86.00               |                97   |             76.37 |                        0.49 |          1012.47 |         983.39 |       1708.44 |             21.31 |
| SimpleX    | graph         |     78 |        0 | 59.50               |                70.5 |             67.51 |                        0.27 |           104.54 |         167.92 |       1313.24 |              3.64 |
| MultiDAE   | VAE           |     78 |        0 | 31.00               |                42   |             52.77 |                        0.22 |            93.67 |         100.3  |        821.87 |              2.17 |
| MultiVAE   | VAE           |     78 |        0 | 22.50               |                33.5 |             49.33 |                        0.18 |            83.96 |          96.26 |        739.67 |              2.09 |
| RecVAE     | VAE           |     78 |        0 | 23.50               |                34.5 |             47.76 |                        0.12 |            97.84 |         141.86 |        708.15 |              3.07 |
| NCEPLRec   | other         |     78 |        0 | 100.00              |               100   |            100    |                        1    |           270.92 |         410.18 |       1992.66 |              8.89 |

## 8. Figure 1

![Figure 1](analysis/figure1_followup.png)

PDF: analysis/figure1_followup.pdf
