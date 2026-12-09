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

Final: 3 datasets, 9 instances (0 used in full, 1 seed; 3 with 3 seeds): Alibaba-iFashion, Amazon_Clothing_Shoes_and_Jewelry, KGRec-music.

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

Best-of model chosen per instance: {'EASE': 6, 'LightGCN': 1, 'CDAE': 1, 'SpectralCF': 1}. Families covered by the best-of set: all six. No ties at the top of validation NDCG@10.

## 3. Per dataset (sorted by the primary target)

| dataset                           | best model (per seed)      |   best NDCG@10 |   most-popular NDCG@10 |   random NDCG@10 |   target log(best/MP) |   RMSE_SC norm |   d_spec |   seeds |
|:----------------------------------|:---------------------------|---------------:|-----------------------:|-----------------:|----------------------:|---------------:|---------:|--------:|
| KGRec-music                       | EASE, EASE, EASE           |        0.3642  |               0.03677  |        0.001749  |              2.293    |          1.062 |   2.13   |       3 |
| Alibaba-iFashion                  | EASE, EASE, EASE           |        0.0198  |               0.002354 |        0.0001344 |              2.131    |          1.019 |   0.1132 |       3 |
| Amazon_Clothing_Shoes_and_Jewelry | LightGCN, CDAE, SpectralCF |        0.01693 |               0.01683  |        0.0001516 |              0.006295 |          1.022 |   0.5367 |       3 |

NDCG values are means over seeds; the target is the mean over seeds of the log ratio. Model metrics are stored by RecBole with 4 decimals; the references are exact.

## 4. Primary tests (H1, H2)

| hypothesis   | predictor                   | predicted_sign   |   n | rho   | ci_lo   | ci_hi   | p   |   p_holm | supported   | partial_rho   | partial_ci_lo   | partial_ci_hi   | partial_p   | adds_value   |
|:-------------|:----------------------------|:-----------------|----:|:------|:--------|:--------|:----|---------:|:------------|:--------------|:----------------|:----------------|:------------|:-------------|
| H1           | RMSE_SC normalised (binary) | -                |   3 |       |         |         |     |        1 | False       |               |                 |                 |             | False        |
| H2           | d_spec (binary)             | +                |   3 |       |         |         |     |        1 | False       |               |                 |                 |             | False        |

Spearman across datasets, bootstrap 95% percentile CI over datasets (2,000 resamples), Holm over the two two-sided p. Partial: Spearman controlling for sparsity and mean interactions per user; "adds_value" = partial CI excludes 0 in the predicted direction.

## 5. Full correlation table (primary target)

| variable                        | kind     |   n | rho   | ci_lo   | ci_hi   | p   |
|:--------------------------------|:---------|----:|:------|:--------|:--------|:----|
| RMSE_SC normalised (binary)     | ours     |   3 |       |         |         |     |
| d_spec (binary)                 | ours     |   3 |       |         |         |     |
| RMSE_SC raw (binary)            | ours     |   3 |       |         |         |     |
| RMSE_SC normalised (ratings)    | ours     |   1 |       |         |         |     |
| d_spec (ratings)                | ours     |   1 |       |         |         |     |
| sparsity                        | baseline |   3 |       |         |         |     |
| effective rank                  | baseline |   3 |       |         |         |     |
| SVD RMSE                        | baseline |   3 |       |         |         |     |
| mean interactions per user      | baseline |   3 |       |         |         |     |
| popularity Gini                 | baseline |   3 |       |         |         |     |
| popularity entropy (normalised) | baseline |   3 |       |         |         |     |
| n_items                         | baseline |   3 |       |         |         |     |
| n_users                         | baseline |   3 |       |         |         |     |

## 6. Secondary analyses (exploratory)

| target                                                           | hypothesis          | predictor                    |   n | rho   | ci_lo   | ci_hi   | p   | ci_excludes_0_predicted   | partial_rho   | partial_ci_lo   | partial_ci_hi   |
|:-----------------------------------------------------------------|:--------------------|:-----------------------------|----:|:------|:--------|:--------|:----|:--------------------------|:--------------|:----------------|:----------------|
| log(best/most-popular) P@10                                      | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) P@10                                      | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) RECALL@10                                 | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) RECALL@10                                 | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) MRR@10                                    | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) MRR@10                                    | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) P@20                                      | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) P@20                                      | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) RECALL@20                                 | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) RECALL@20                                 | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) NDCG@20                                   | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) NDCG@20                                   | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) MRR@20                                    | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) MRR@20                                    | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/random) NDCG@10                                         | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/random) NDCG@10                                         | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| log(most-popular/random) NDCG@10                                 | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| log(most-popular/random) NDCG@10                                 | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| LightGCN in place of best-of: log(LightGCN/most-popular) NDCG@10 | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| EASE in place of best-of: log(EASE/most-popular) NDCG@10         | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| best of family neighbourhood: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| best of family latent factor: log(model/most-popular) NDCG@10    | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| best of family latent factor: log(model/most-popular) NDCG@10    | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| best of family neural: log(model/most-popular) NDCG@10           | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| best of family neural: log(model/most-popular) NDCG@10           | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| best of family graph: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| best of family graph: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| best of family VAE: log(model/most-popular) NDCG@10              | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| best of family VAE: log(model/most-popular) NDCG@10              | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| best of family other: log(model/most-popular) NDCG@10            | H1                  | RMSE_SC normalised (binary)  |   3 |       |         |         |     | False                     |               |                 |                 |
| best of family other: log(model/most-popular) NDCG@10            | H2                  | d_spec (binary)              |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC raw (binary)         |   3 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | RMSE_SC normalised (ratings) |   1 |       |         |         |     | False                     |               |                 |                 |
| log(best/most-popular) NDCG@10 (primary target)                  | secondary predictor | d_spec (ratings)             |   1 |       |         |         |     | False                     |               |                 |                 |

|rho| differences, ours minus baseline (primary target, paired bootstrap):

| ours                        | baseline                        |   n | abs_rho_ours   | abs_rho_baseline   | diff   | ci_lo   | ci_hi   |
|:----------------------------|:--------------------------------|----:|:---------------|:-------------------|:-------|:--------|:--------|
| RMSE_SC normalised (binary) | sparsity                        |   3 |                |                    |        |         |         |
| RMSE_SC normalised (binary) | effective rank                  |   3 |                |                    |        |         |         |
| RMSE_SC normalised (binary) | SVD RMSE                        |   3 |                |                    |        |         |         |
| RMSE_SC normalised (binary) | mean interactions per user      |   3 |                |                    |        |         |         |
| RMSE_SC normalised (binary) | popularity Gini                 |   3 |                |                    |        |         |         |
| RMSE_SC normalised (binary) | popularity entropy (normalised) |   3 |                |                    |        |         |         |
| RMSE_SC normalised (binary) | n_items                         |   3 |                |                    |        |         |         |
| RMSE_SC normalised (binary) | n_users                         |   3 |                |                    |        |         |         |
| d_spec (binary)             | sparsity                        |   3 |                |                    |        |         |         |
| d_spec (binary)             | effective rank                  |   3 |                |                    |        |         |         |
| d_spec (binary)             | SVD RMSE                        |   3 |                |                    |        |         |         |
| d_spec (binary)             | mean interactions per user      |   3 |                |                    |        |         |         |
| d_spec (binary)             | popularity Gini                 |   3 |                |                    |        |         |         |
| d_spec (binary)             | popularity entropy (normalised) |   3 |                |                    |        |         |         |
| d_spec (binary)             | n_items                         |   3 |                |                    |        |         |         |
| d_spec (binary)             | n_users                         |   3 |                |                    |        |         |         |
| RMSE_SC raw (binary)        | sparsity                        |   3 |                |                    |        |         |         |
| RMSE_SC raw (binary)        | effective rank                  |   3 |                |                    |        |         |         |
| RMSE_SC raw (binary)        | SVD RMSE                        |   3 |                |                    |        |         |         |
| RMSE_SC raw (binary)        | mean interactions per user      |   3 |                |                    |        |         |         |
| RMSE_SC raw (binary)        | popularity Gini                 |   3 |                |                    |        |         |         |
| RMSE_SC raw (binary)        | popularity entropy (normalised) |   3 |                |                    |        |         |         |
| RMSE_SC raw (binary)        | n_items                         |   3 |                |                    |        |         |         |
| RMSE_SC raw (binary)        | n_users                         |   3 |                |                    |        |         |         |

## 7. Stopping epochs and time per model

| model      | family        |   runs |   failed | best_epoch_median   |   epochs_run_median |   epochs_run_mean |   share_reaching_100_epochs |   seconds_median |   seconds_mean |   seconds_max |   gpu_hours_total |
|:-----------|:--------------|-------:|---------:|:--------------------|--------------------:|------------------:|----------------------------:|-----------------:|---------------:|--------------:|------------------:|
| ItemKNN    | neighbourhood |      9 |        0 | 1.00                |                   1 |              1    |                        0    |            88.06 |          87.55 |        147.11 |              0.22 |
| BPR        | latent factor |      9 |        0 | 28.00               |                  39 |             47.11 |                        0    |            75.26 |          84.64 |        125.37 |              0.21 |
| DMF        | latent factor |      9 |        0 | 28.00               |                  39 |             34    |                        0    |           160.9  |         144.49 |        199.08 |              0.36 |
| ENMF       | latent factor |      9 |        0 | 95.00               |                 100 |             73.89 |                        0.56 |           195.37 |         155.89 |        285.98 |              0.39 |
| NeuMF      | neural        |      9 |        0 | 7.00                |                  18 |             22.67 |                        0    |           501.61 |         548.52 |       1144.91 |              1.37 |
| CDAE       | neural        |      9 |        0 | 69.00               |                  80 |             69    |                        0.44 |           133.9  |         147.43 |        343.13 |              0.37 |
| EASE       | neural        |      9 |        0 |                     |                   0 |              0    |                        0    |          1296.41 |        1780.68 |       4567.3  |              4.45 |
| SpectralCF | graph         |      9 |        0 | 15.00               |                  26 |             34.22 |                        0.11 |           234.48 |         292.68 |        477.73 |              0.73 |
| NGCF       | graph         |      9 |        0 | 64.00               |                  75 |             81.78 |                        0.33 |           617.03 |         572.38 |        786.08 |              1.43 |
| LightGCN   | graph         |      9 |        0 | 97.00               |                 100 |             70.67 |                        0.67 |           262.97 |         292.19 |        547.28 |              0.73 |
| SGL        | graph         |      9 |        0 | 78.00               |                  89 |             70.22 |                        0.33 |          1000.42 |         996.96 |       1628.13 |              2.49 |
| SimpleX    | graph         |      9 |        0 | 96.00               |                 100 |             95.56 |                        0.67 |           293.61 |         265.02 |        435.5  |              0.66 |
| MultiDAE   | VAE           |      9 |        0 | 19.00               |                  30 |             48.11 |                        0.33 |           119.34 |         105.89 |        188.85 |              0.26 |
| MultiVAE   | VAE           |      9 |        0 | 15.00               |                  26 |             47.33 |                        0.33 |           118.41 |         102.08 |        167.55 |              0.26 |
| RecVAE     | VAE           |      9 |        0 | 11.00               |                  22 |             47.22 |                        0.33 |           177.58 |         147.37 |        250.59 |              0.37 |
| NCEPLRec   | other         |      9 |        0 | 100.00              |                 100 |            100    |                        1    |           558.65 |         605.26 |       1212.1  |              1.51 |

## 8. Figure 1

![Figure 1](analysis/figure1_new3.png)

PDF: analysis/figure1_new3.pdf
