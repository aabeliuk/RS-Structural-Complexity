| data                                            | hypothesis   | rho                   |   p_holm | supported   | partial               | adds_value   |
|:------------------------------------------------|:-------------|:----------------------|---------:|:------------|:----------------------|:-------------|
| full size (arm 1, 14 models)                    | H1           | -0.367 [-0.81, +0.18] |    0.393 | False       | -0.403 [-0.89, +0.35] | False        |
| full size (arm 1, 14 models)                    | H2           | -0.077 [-0.66, +0.53] |    0.794 | False       | +0.046 [-0.65, +0.65] | False        |
| 400k, same 14 datasets (15-model follow-up set) | H1           | -0.389 [-0.79, +0.19] |    0.338 | False       | -0.385 [-0.84, +0.45] | False        |
| 400k, same 14 datasets (15-model follow-up set) | H2           | -0.121 [-0.69, +0.49] |    0.681 | False       | -0.004 [-0.65, +0.66] | False        |
| 400k, same 14 datasets (arm 1 14-model set)     | H1           | -0.389 [-0.79, +0.19] |    0.338 | False       | -0.385 [-0.84, +0.45] | False        |
| 400k, same 14 datasets (arm 1 14-model set)     | H2           | -0.121 [-0.69, +0.49] |    0.681 | False       | -0.004 [-0.65, +0.66] | False        |

Full correlation table, primary target

| variable                        | full size (arm 1, 14 models)   | 400k, same 14 datasets (arm 1 14-model set)   |
|:--------------------------------|:-------------------------------|:----------------------------------------------|
| RMSE_SC normalised (binary)     | -0.367 [-0.81, +0.18]          | -0.389 [-0.79, +0.19]                         |
| d_spec (binary)                 | -0.077 [-0.66, +0.53]          | -0.121 [-0.69, +0.49]                         |
| RMSE_SC raw (binary)            | -0.121 [-0.64, +0.44]          | -0.121 [-0.64, +0.44]                         |
| RMSE_SC normalised (ratings)    | +0.800 [-1.00, +1.00] n=4      | +0.800 [-1.00, +1.00] n=4                     |
| d_spec (ratings)                | +0.400 [-1.00, +1.00] n=4      | +0.400 [-1.00, +1.00] n=4                     |
| sparsity                        | +0.178 [-0.47, +0.76]          | +0.165 [-0.49, +0.75]                         |
| effective rank                  | +0.055 [-0.49, +0.61]          | +0.055 [-0.49, +0.61]                         |
| SVD RMSE                        | +0.174 [-0.43, +0.71]          | +0.187 [-0.42, +0.71]                         |
| mean interactions per user      | -0.130 [-0.59, +0.46]          | -0.130 [-0.59, +0.46]                         |
| popularity Gini                 | -0.464 [-0.84, +0.09]          | -0.499 [-0.85, +0.08]                         |
| popularity entropy (normalised) | +0.525 [-0.11, +0.89]          | +0.534 [-0.09, +0.87]                         |
| n_items                         | +0.090 [-0.44, +0.58]          | +0.121 [-0.43, +0.60]                         |
| n_users                         | +0.042 [-0.55, +0.61]          | +0.086 [-0.55, +0.74]                         |

Per dataset: full size vs 400k (arm 1 model set)

| dataset           | best_models   |   best_test_ndcg@10 |   mostpop_test_ndcg@10 |   log_best_mp_ndcg@10 |   sc_rmse_norm_binary |   d_spec_binary |   log_best_mp_ndcg@10_400k |   sc_rmse_norm_binary_400k |   d_spec_binary_400k |
|:------------------|:--------------|--------------------:|-----------------------:|----------------------:|----------------------:|----------------:|---------------------------:|---------------------------:|---------------------:|
| retailrocket-view | EASE          |              0.1265 |               0.005451 |               3.145   |                 1.09  |          0.2423 |                    3.145   |                      1.09  |               0.2423 |
| pinterest         | EASE          |              0.069  |               0.004926 |               2.64    |                 1.018 |          2.912  |                    2.471   |                      1.024 |               1.325  |
| KGRec-music       | NCEPLRec      |              0.3922 |               0.03655  |               2.373   |                 1.046 |          3.387  |                    2.293   |                      1.062 |               2.13   |
| book-crossing     | EASE          |              0.0587 |               0.01243  |               1.552   |                 1.089 |          0.4943 |                    1.349   |                      1.109 |               0.4444 |
| lastfm            | RecVAE        |              0.2344 |               0.06533  |               1.278   |                 1.2   |          0.5861 |                    1.278   |                      1.2   |               0.5861 |
| Behance           | EASE          |              0.0204 |               0.007104 |               1.055   |                 1.054 |          1.275  |                    0.9549  |                      1.07  |               0.8165 |
| RentTheRunway     | EASE          |              0.0083 |               0.003698 |               0.8085  |                 1.107 |          0.1146 |                    0.8085  |                      1.107 |               0.1146 |
| mind              | RecVAE        |              0.0248 |               0.01483  |               0.5141  |                 1.21  |          1.096  |                    0.5141  |                      1.21  |               1.096  |
| BeerAdvocate      | EASE          |              0.0426 |               0.02592  |               0.497   |                 1.07  |          3.736  |                    0.4719  |                      1.177 |               1.852  |
| ta-feng           | EASE          |              0.067  |               0.04272  |               0.4501  |                 1.057 |          1.546  |                    0.4035  |                      1.065 |               1.021  |
| ml-1m             | EASE          |              0.0818 |               0.06381  |               0.2484  |                 1.105 |          4.092  |                    0.2793  |                      1.166 |               2.438  |
| foursquare_TKY    | LightGCN      |              0.1903 |               0.1493   |               0.2425  |                 1.141 |          0.4437 |                    0.2425  |                      1.141 |               0.4437 |
| Food              | MultiVAE      |              0.0155 |               0.01265  |               0.2034  |                 1.075 |          0.3389 |                    0.153   |                      1.085 |               0.2946 |
| steam             | SpectralCF    |              0.0638 |               0.0595   |               0.06986 |                 1.187 |          1.446  |                    0.06986 |                      1.187 |               1.446  |
rank agreement full vs 400k, log_best_mp_ndcg@10: +1.000 [+1.00, +1.00]
rank agreement full vs 400k, sc_rmse_norm_binary: +0.873 [+0.48, +1.00]
rank agreement full vs 400k, d_spec_binary: +0.965 [+0.81, +1.00]

EXPLORATORY: full-5-core predictors vs the 400k primary target (14 datasets)
  sc_rmse_norm_binary (full) vs 400k target: -0.367 [-0.81, +0.18]
  d_spec_binary (full) vs 400k target: -0.077 [-0.66, +0.53]
  gini_item_pop (full) vs 400k target: -0.464 [-0.84, +0.09]

Model lists: arm 1 ['ItemKNN', 'BPR', 'DMF', 'NeuMF', 'CDAE', 'EASE', 'SpectralCF', 'NGCF', 'LightGCN', 'SimpleX', 'MultiDAE', 'MultiVAE', 'RecVAE', 'NCEPLRec'] | failed in arm 1: {'ENMF': ['BeerAdvocate__full', 'book-crossing__full'], 'SGL': ['BeerAdvocate__full', 'pinterest__full']}
400k follow-up set: ['ItemKNN', 'BPR', 'DMF', 'NeuMF', 'CDAE', 'EASE', 'SpectralCF', 'NGCF', 'LightGCN', 'SGL', 'SimpleX', 'MultiDAE', 'MultiVAE', 'RecVAE', 'NCEPLRec']
