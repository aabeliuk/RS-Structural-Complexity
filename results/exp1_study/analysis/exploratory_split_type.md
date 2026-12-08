7 additions, per dataset (sorted by the target):

| dataset            | best_models      |   best_test_ndcg@10 |   mostpop_test_ndcg@10 |   random_test_ndcg@10 |   log_best_mp_ndcg@10 |   sc_rmse_norm_binary |   d_spec_binary |   gini_item_pop |   seeds |
|:-------------------|:-----------------|--------------------:|-----------------------:|----------------------:|----------------------:|----------------------:|----------------:|----------------:|--------:|
| retailrocket-view  | EASE             |             0.1265  |               0.005451 |             0.0002709 |               3.145   |                 1.09  |          0.2423 |          0.4231 |       1 |
| gowalla            | EASE, EASE, EASE |             0.0844  |               0.01566  |             0.0001527 |               1.684   |                 1.04  |          1.073  |          0.4216 |       3 |
| mind               | RecVAE           |             0.0248  |               0.01483  |             0.001728  |               0.5141  |                 1.21  |          1.096  |          0.6868 |       1 |
| ta-feng            | EASE, EASE, EASE |             0.06297 |               0.04206  |             0.000472  |               0.4035  |                 1.065 |          1.021  |          0.6097 |       3 |
| foursquare_TKY     | SGL              |             0.186   |               0.1493   |             0.001102  |               0.2197  |                 1.141 |          0.4437 |          0.5691 |       1 |
| tmall-buy          | EASE, EASE, EASE |             0.04567 |               0.04053  |             0.0001612 |               0.1195  |                 1.032 |          0.8062 |          0.4767 |       3 |
| Amazon_Electronics | EASE, EASE, EASE |             0.01083 |               0.01009  |             0.0001788 |               0.07104 |                 1.041 |          0.8895 |          0.5354 |       3 |

Best-of model per instance, extended set: {'EASE': 53, 'SGL': 5, 'RecVAE': 5, 'MultiVAE': 2, 'ItemKNN': 2, 'MultiDAE': 1, 'SpectralCF': 1}

Where the 7 additions fall in the 27-dataset ranking of the target (1 = largest gain):
{'retailrocket-view': 2.0, 'gowalla': 6.0, 'mind': 19.0, 'ta-feng': 21.0, 'foursquare_TKY': 23.0, 'tmall-buy': 25.0, 'Amazon_Electronics': 26.0}

EXPLORATORY, NOT PRE-SPECIFIED: H1 and popularity Gini by split type (temporal = dataset has timestamps; random = no timestamps)

| set         | subset         | H1_RMSE_SC_norm             | popularity_Gini             | datasets                                                        |
|:------------|:---------------|:----------------------------|:----------------------------|:----------------------------------------------------------------|
| primary 20  | all            | -0.574 [-0.87, -0.13]* n=20 | -0.537 [-0.87, -0.03]* n=20 |                                                                 |
| primary 20  | temporal split | -0.820 [-0.96, -0.44]* n=14 | -0.644 [-0.93, -0.16]* n=14 |                                                                 |
| primary 20  | random split   | -0.486 [-1.00, +1.00] n=6   | -0.600 [-1.00, +0.80] n=6   | GoodReads, anime, book-crossing, lastfm, pinterest, yahoo-music |
| extended 27 | all            | -0.369 [-0.71, +0.05] n=27  | -0.513 [-0.77, -0.14]* n=27 |                                                                 |
| extended 27 | temporal split | -0.443 [-0.80, +0.02] n=21  | -0.583 [-0.83, -0.16]* n=21 |                                                                 |
| extended 27 | random split   | -0.486 [-1.00, +1.00] n=6   | -0.600 [-1.00, +0.80] n=6   | GoodReads, anime, book-crossing, lastfm, pinterest, yahoo-music |

(The 7 additions all have timestamps: the random-split subset is the same 6 datasets in both sets.)
