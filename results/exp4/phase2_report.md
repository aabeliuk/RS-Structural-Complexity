EXPERIMENT 4, PHASE 2 (confirmatory), 10 added datasets, seed-0 instance.

Alignment check (recomputed vs stored main-study predictors on the seed-0 matrix):
|                                   |   sc_rmse_norm_diff |   d_spec_diff |
|:----------------------------------|--------------------:|--------------:|
| gowalla                           |             0.0e+00 |       0.0e+00 |
| foursquare_TKY                    |             0.0e+00 |       0.0e+00 |
| tmall-buy                         |             0.0e+00 |       0.0e+00 |
| retailrocket-view                 |             0.0e+00 |       0.0e+00 |
| ta-feng                           |             0.0e+00 |       0.0e+00 |
| mind                              |             0.0e+00 |       0.0e+00 |
| Amazon_Electronics                |             2.2e-16 |       0.0e+00 |
| KGRec-music                       |             0.0e+00 |       0.0e+00 |
| Amazon_Clothing_Shoes_and_Jewelry |             0.0e+00 |       0.0e+00 |
| Alibaba-iFashion                  |             0.0e+00 |       2.8e-17 |
All within 1e-12: True; null invariants asserted for every dataset; retained share at q = 1: gowalla 0.006, foursquare_TKY 0.053, tmall-buy 0.004, retailrocket-view 0.012, ta-feng 0.018, mind 0.031, Amazon_Electronics 0.002, KGRec-music 0.046, Amazon_Clothing_Shoes_and_Jewelry 0.001, Alibaba-iFashion 0.001

Per-dataset values:

| dataset                           |   log_best_mp_ndcg@10 |   gini_item_pop |   entropy_item_pop |   sc_rmse_norm_binary |   sparsity |    H10a |   H10b |   c6_gain_uncorrected |   C8_d_spec |   C8_d_spec_rel |
|:----------------------------------|----------------------:|----------------:|-------------------:|----------------------:|-----------:|--------:|-------:|----------------------:|------------:|----------------:|
| gowalla                           |                1.6844 |          0.4216 |             0.9587 |                1.0398 |     0.9995 |  1.6499 | 0.037  |                1.6441 |      0.8657 |          0.0343 |
| foursquare_TKY                    |                0.2197 |          0.5691 |             0.9118 |                1.1407 |     0.9935 | -0.1806 | 0.0102 |               -0.1942 |      0.2043 |          0.0088 |
| tmall-buy                         |                0.1195 |          0.4767 |             0.9467 |                1.0315 |     0.9997 | -0.4538 | 0.0108 |               -0.4563 |      0.2076 |          0.0091 |
| retailrocket-view                 |                3.1445 |          0.4231 |             0.9649 |                1.0903 |     0.9995 |  1.1142 | 0.0029 |                1.0699 |      0.0654 |          0.0027 |
| ta-feng                           |                0.4035 |          0.6097 |             0.9164 |                1.0654 |     0.9982 |  0.3219 | 0.0097 |                0.3157 |      0.2611 |          0.0094 |
| mind                              |                0.5141 |          0.6868 |             0.868  |                1.2099 |     0.9971 | -0.6564 | 0.0028 |               -0.6681 |      0.0723 |          0.0022 |
| Amazon_Electronics                |                0.071  |          0.5354 |             0.9324 |                1.0405 |     0.9998 | -0.3623 | 0.0009 |               -0.3664 |      0.0213 |          0.0009 |
| KGRec-music                       |                2.2931 |          0.5785 |             0.9326 |                1.0624 |     0.9859 |  1.6362 | 0.04   |                1.6361 |      1.5261 |          0.0371 |
| Amazon_Clothing_Shoes_and_Jewelry |                0.0063 |          0.4616 |             0.9556 |                1.0224 |     0.9998 | -1.1959 | 0.0001 |               -1.1957 |      0.0037 |          0.0001 |
| Alibaba-iFashion                  |                2.1312 |          0.3376 |             0.9792 |                1.0193 |     0.9995 |  1.0251 | 0.0006 |                1.0259 |      0.0114 |         -0.0001 |

PRIMARY (confirmatory, Holm over the two)

| test   | candidate                  |   n |    rho |   ci_lo |   ci_hi |      p |   p_holm | supported   |
|:-------|:---------------------------|----:|-------:|--------:|--------:|-------:|---------:|:------------|
| H10a   | C6-gain, k = 50, corrected |  10 | 0.7818 |  0.3208 |  0.9877 | 0.0075 |   0.0151 | True        |
| H10b   | C8 d_spec_norm, null q = 1 |  10 | 0.3576 | -0.4692 |  0.9006 | 0.3104 |   0.3104 | False       |

For comparison only, same 10 datasets:

| variable                     | rho_with_target        |
|:-----------------------------|:-----------------------|
| popularity Gini              | -0.176 [-0.67, +0.69]  |
| popularity entropy           | +0.370 [-0.40, +0.81]  |
| normalised RMSE_SC           | +0.236 [-0.48, +0.86]  |
| C6-gain uncorrected (k = 50) | +0.782 [+0.32, +0.99]* |
| C8 plain d_spec              | +0.345 [-0.48, +0.93]  |
| C8 d_spec_rel                | +0.309 [-0.43, +0.93]  |

POOLED OVER ALL 30 DATASETS (mixes exploratory [20] and confirmatory [10] data)

| candidate   | target                 | partial_gini           | partial_sparsity       |
|:------------|:-----------------------|:-----------------------|:-----------------------|
| H10a        | +0.884 [+0.73, +0.95]* | +0.864 [+0.69, +0.94]* | +0.886 [+0.73, +0.95]* |
| H10b        | +0.568 [+0.29, +0.76]* | +0.521 [+0.15, +0.74]* | +0.569 [+0.26, +0.77]* |

Correlation between the two candidates (30 datasets): +0.572 [+0.23, +0.77]*; on the 10 added datasets: +0.576 [-0.25, +0.94]
