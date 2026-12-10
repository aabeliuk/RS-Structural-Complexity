EXPLORATORY (existing results only): oracle target = best model chosen on the TEST set, per metric; 30 datasets;
models = the follow-up best-of set (15); dataset value = mean over seeds of log(best test metric / most-popular).

NDCG@10: oracle model = validation-selected model on 62 of 78 instances; oracle target minus validation target (dataset level): median +0.000, max +0.079

### all 30: NDCG@10

| variable               | validation_selected    | test_selected_oracle   |
|:-----------------------|:-----------------------|:-----------------------|
| H1: normalised RMSE_SC | -0.305 [-0.65, +0.10]  | -0.304 [-0.65, +0.10]  |
| H2: d_spec             | -0.114 [-0.48, +0.28]  | -0.112 [-0.48, +0.28]  |
| popularity Gini        | -0.451 [-0.73, -0.06]* | -0.453 [-0.74, -0.06]* |
| C6-gain (k = 50)       | +0.884 [+0.73, +0.95]* | +0.884 [+0.73, +0.95]* |

Rank correlation between the two targets: +1.000 [+0.99, +1.00]*

### 20 main: NDCG@10

| variable               | validation_selected    | test_selected_oracle   |
|:-----------------------|:-----------------------|:-----------------------|
| H1: normalised RMSE_SC | -0.574 [-0.87, -0.13]* | -0.574 [-0.87, -0.13]* |
| H2: d_spec             | -0.286 [-0.69, +0.23]  | -0.286 [-0.69, +0.23]  |
| popularity Gini        | -0.537 [-0.87, -0.03]* | -0.537 [-0.87, -0.03]* |
| C6-gain (k = 50)       | +0.786 [+0.41, +0.95]* | +0.786 [+0.41, +0.95]* |

Rank correlation between the two targets: +1.000 [+1.00, +1.00]*

### all 30, the other metrics (oracle target; validation-selected target in brackets)

| metric       |   targets_rank_corr | H1: normalised RMSE_SC   | H2: d_spec    | popularity Gini   | C6-gain (k = 50)   |
|:-------------|--------------------:|:-------------------------|:--------------|:------------------|:-------------------|
| precision@10 |               0.999 | -0.35 (-0.35)            | -0.14 (-0.14) | -0.48 (-0.49)     | +0.85 (+0.85)      |
| recall@10    |               1     | -0.33 (-0.33)            | -0.12 (-0.12) | -0.47 (-0.47)     | +0.89 (+0.89)      |
| ndcg@10      |               1     | -0.30 (-0.30)            | -0.11 (-0.11) | -0.45 (-0.45)     | +0.88 (+0.88)      |
| mrr@10       |               1     | -0.35 (-0.35)            | -0.15 (-0.15) | -0.50 (-0.49)     | +0.86 (+0.86)      |
| precision@20 |               0.998 | -0.39 (-0.39)            | -0.15 (-0.15) | -0.50 (-0.49)     | +0.86 (+0.85)      |
| recall@20    |               0.996 | -0.34 (-0.33)            | -0.10 (-0.08) | -0.47 (-0.46)     | +0.90 (+0.91)      |
| ndcg@20      |               1     | -0.31 (-0.31)            | -0.11 (-0.11) | -0.46 (-0.46)     | +0.89 (+0.89)      |
| mrr@20       |               1     | -0.35 (-0.35)            | -0.14 (-0.14) | -0.50 (-0.50)     | +0.87 (+0.87)      |

Per dataset (NDCG@10):

| dataset                           |   log_best_mp_ndcg@10 |   oracle_ndcg@10 |   diff |
|:----------------------------------|----------------------:|-----------------:|-------:|
| Twitch-100k                       |                 1.413 |            1.493 |  0.079 |
| gowalla                           |                 1.684 |            1.728 |  0.044 |
| Amazon_Electronics                |                 0.071 |            0.096 |  0.025 |
| foursquare_TKY                    |                 0.22  |            0.243 |  0.023 |
| ml-1m                             |                 0.279 |            0.291 |  0.011 |
| yahoo-music                       |                 1.203 |            1.211 |  0.008 |
| Food                              |                 0.153 |            0.157 |  0.004 |
| Amazon_Clothing_Shoes_and_Jewelry |                 0.006 |            0.01  |  0.004 |
| lastfm                            |                 1.274 |            1.278 |  0.003 |
| steam                             |                 0.07  |            0.07  |  0     |
| tmall-buy                         |                 0.119 |            0.119 |  0     |
| mind                              |                 0.514 |            0.514 |  0     |
| Alibaba-iFashion                  |                 2.131 |            2.131 |  0     |
| netflix                           |                 0.666 |            0.666 |  0     |
| pinterest                         |                 2.471 |            2.471 |  0     |
| ta-feng                           |                 0.404 |            0.404 |  0     |
| retailrocket-view                 |                 3.145 |            3.145 |  0     |
| anime                             |                 1.198 |            1.198 |  0     |
| book-crossing                     |                 1.349 |            1.349 |  0     |
| Amazon_Books                      |                 1.905 |            1.905 |  0     |
| RentTheRunway                     |                 0.809 |            0.809 |  0     |
| RateBeer                          |                 0.684 |            0.684 |  0     |
| KGRec-music                       |                 2.293 |            2.293 |  0     |
| GoodReads                         |                 1.157 |            1.157 |  0     |
| DianPing                          |                 3.547 |            3.547 |  0     |
| BeerAdvocate                      |                 0.472 |            0.472 |  0     |
| Amazon_Movies_and_TV              |                 0.929 |            0.929 |  0     |
| yelp2022                          |                 1.689 |            1.689 |  0     |
| Behance                           |                 0.955 |            0.955 | -0     |
| Amazon_Grocery_and_Gourmet_Food   |                 0.965 |            0.965 | -0     |
