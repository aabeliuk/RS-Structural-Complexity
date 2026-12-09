A value is trying to be set on a copy of a slice from a DataFrame.
Try using .loc[row_indexer,col_indexer] = value instead

See the caveats in the documentation: https://pandas.pydata.org/pandas-docs/stable/user_guide/indexing.html#returning-a-view-versus-a-copy
Full correlation table, primary target, three analysis sets

| variable                        | main (20)              | extended (27)          | followup (30)          |
|:--------------------------------|:-----------------------|:-----------------------|:-----------------------|
| RMSE_SC normalised (binary)     | -0.574 [-0.87, -0.13]* | -0.369 [-0.71, +0.05]  | -0.305 [-0.65, +0.10]  |
| d_spec (binary)                 | -0.286 [-0.69, +0.23]  | -0.172 [-0.53, +0.23]  | -0.114 [-0.48, +0.28]  |
| RMSE_SC raw (binary)            | +0.096 [-0.37, +0.59]  | -0.137 [-0.47, +0.28]  | -0.176 [-0.53, +0.22]  |
| RMSE_SC normalised (ratings)    | -0.258 [-0.79, +0.47]  | -0.213 [-0.77, +0.48]  | -0.036 [-0.64, +0.61]  |
| d_spec (ratings)                | +0.044 [-0.62, +0.73]  | +0.029 [-0.58, +0.65]  | +0.136 [-0.45, +0.68]  |
| sparsity                        | +0.406 [-0.03, +0.73]  | +0.200 [-0.23, +0.59]  | +0.045 [-0.38, +0.46]  |
| effective rank                  | +0.385 [-0.09, +0.75]  | +0.287 [-0.08, +0.60]  | +0.277 [-0.09, +0.55]  |
| SVD RMSE                        | +0.511 [+0.08, +0.80]* | +0.238 [-0.17, +0.62]  | +0.144 [-0.27, +0.51]  |
| mean interactions per user      | -0.260 [-0.66, +0.18]  | -0.024 [-0.44, +0.33]  | +0.103 [-0.31, +0.47]  |
| popularity Gini                 | -0.537 [-0.87, -0.03]* | -0.513 [-0.77, -0.14]* | -0.451 [-0.73, -0.06]* |
| popularity entropy (normalised) | +0.541 [+0.03, +0.86]* | +0.538 [+0.16, +0.80]* | +0.495 [+0.10, +0.77]* |
| n_items                         | +0.367 [-0.16, +0.75]  | +0.299 [-0.11, +0.65]  | +0.229 [-0.18, +0.57]  |
| n_users                         | +0.314 [-0.12, +0.70]  | +0.107 [-0.30, +0.54]  | -0.014 [-0.42, +0.41]  |

The three new datasets (values; n = 3, no inference)

| dataset                           | best_models                |   best_test_ndcg@10 |   mostpop_test_ndcg@10 |   random_test_ndcg@10 |   log_best_mp_ndcg@10 |   sc_rmse_norm_binary |   d_spec_binary |   gini_item_pop |   rank_among_30 |
|:----------------------------------|:---------------------------|--------------------:|-----------------------:|----------------------:|----------------------:|----------------------:|----------------:|----------------:|----------------:|
| KGRec-music                       | EASE, EASE, EASE           |             0.3642  |               0.03677  |             0.001749  |              2.293    |                 1.062 |          2.13   |          0.5785 |               4 |
| Alibaba-iFashion                  | EASE, EASE, EASE           |             0.0198  |               0.002354 |             0.0001344 |              2.131    |                 1.019 |          0.1132 |          0.3376 |               5 |
| Amazon_Clothing_Shoes_and_Jewelry | LightGCN, CDAE, SpectralCF |             0.01693 |               0.01683  |             0.0001516 |              0.006295 |                 1.022 |          0.5367 |          0.4616 |              30 |
Spearman over the 3 (descriptive only): H1 0.5 | Gini 0.5

EXPLORATORY, NOT PRE-SPECIFIED: H1 and Gini by split type

| set          | subset         | H1                          | Gini                        | random_split_datasets                                                                          |
|:-------------|:---------------|:----------------------------|:----------------------------|:-----------------------------------------------------------------------------------------------|
| primary 20   | all            | -0.574 [-0.87, -0.13]* n=20 | -0.537 [-0.87, -0.03]* n=20 |                                                                                                |
| primary 20   | temporal split | -0.820 [-0.96, -0.44]* n=14 | -0.644 [-0.93, -0.16]* n=14 |                                                                                                |
| primary 20   | random split   | -0.486 [-1.00, +1.00] n=6   | -0.600 [-1.00, +0.80] n=6   | GoodReads, anime, book-crossing, lastfm, pinterest, yahoo-music                                |
| extended 27  | all            | -0.369 [-0.71, +0.05] n=27  | -0.513 [-0.77, -0.14]* n=27 |                                                                                                |
| extended 27  | temporal split | -0.443 [-0.80, +0.02] n=21  | -0.583 [-0.83, -0.16]* n=21 |                                                                                                |
| extended 27  | random split   | -0.486 [-1.00, +1.00] n=6   | -0.600 [-1.00, +0.80] n=6   | GoodReads, anime, book-crossing, lastfm, pinterest, yahoo-music                                |
| follow-up 30 | all            | -0.305 [-0.65, +0.10] n=30  | -0.451 [-0.73, -0.06]* n=30 |                                                                                                |
| follow-up 30 | temporal split | -0.255 [-0.70, +0.26] n=22  | -0.477 [-0.78, +0.03] n=22  |                                                                                                |
| follow-up 30 | random split   | -0.714 [-1.00, +0.11] n=8   | -0.571 [-0.97, +0.19] n=8   | Alibaba-iFashion, GoodReads, KGRec-music, anime, book-crossing, lastfm, pinterest, yahoo-music |
