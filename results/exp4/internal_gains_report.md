EXPLORATORY. Internal gain over most-popular on the C6 removal splits (5 splits, p = 0.1), 30 datasets.
C6-gain recomputed in this run vs the stored Phase 1/2 values: max |difference| 3.8e-04

| score                           | all 30                | 20 main               | 10 added              |
|:--------------------------------|:----------------------|:----------------------|:----------------------|
| C6-gain (SVD k = 50, corrected) | +0.884 [+0.73, +0.95] | +0.786 [+0.41, +0.95] | +0.782 [+0.32, +1.00] |
| ItemKNN internal gain           | +0.847 [+0.67, +0.93] | +0.794 [+0.50, +0.93] | +0.879 [+0.46, +1.00] |
| EASE internal gain              | +0.867 [+0.71, +0.93] | +0.851 [+0.58, +0.96] | +0.818 [+0.38, +0.99] |

Paired differences in Spearman with the target (all 30; bootstrap over datasets, same resamples):
  gain_ease - gain_c6: -0.018 [-0.136, +0.082]
  gain_itemknn - gain_c6: -0.037 [-0.171, +0.057]
  gain_ease - gain_itemknn: +0.020 [-0.068, +0.115]

Correlations among the three internal gains (all 30):
|              |   gain_c6 |   gain_itemknn |   gain_ease |
|:-------------|----------:|---------------:|------------:|
| gain_c6      |     1     |          0.893 |       0.897 |
| gain_itemknn |     0.893 |          1     |       0.919 |
| gain_ease    |     0.897 |          0.919 |       1     |

Compute time per dataset (seconds, 5 splits; includes the recovery scoring):
|      |   C6 |   ItemKNN |   EASE |
|:-----|-----:|----------:|-------:|
| mean |   58 |        29 |   2906 |
| 50%  |   44 |        28 |    257 |
| max  |  187 |        78 |  13897 |
total hours: {'C6': 0.48, 'ItemKNN': 0.24, 'EASE': 24.22} | EASE device: {'gpu': 80, 'cpu': 70}

Per dataset:

| dataset                           |   log_best_mp_ndcg@10 |   gain_c6 |   gain_itemknn |   gain_ease |   C6 |   ItemKNN |   EASE |
|:----------------------------------|----------------------:|----------:|---------------:|------------:|-----:|----------:|-------:|
| DianPing                          |                 3.547 |     2.786 |          3.946 |       4.192 |  187 |        78 |  13897 |
| retailrocket-view                 |                 3.145 |     1.114 |          2.063 |       2.432 |   23 |        13 |     94 |
| pinterest                         |                 2.471 |     2.188 |          2.184 |       2.35  |   43 |        15 |     45 |
| KGRec-music                       |                 2.293 |     1.636 |          1.693 |       1.882 |    8 |         8 |     15 |
| Alibaba-iFashion                  |                 2.131 |     1.025 |          1.04  |       1.949 |   60 |        27 |   6135 |
| Amazon_Books                      |                 1.905 |     0.941 |          1.981 |       2.256 |  110 |        36 |   8477 |
| yelp2022                          |                 1.689 |     1.765 |          1.393 |       2.027 |  114 |        46 |   4949 |
| gowalla                           |                 1.684 |     1.65  |          1.957 |       2.235 |   98 |        46 |  10581 |
| Twitch-100k                       |                 1.413 |     1.444 |          1.877 |       1.971 |  106 |        39 |   4107 |
| book-crossing                     |                 1.349 |     0.307 |          0.548 |       0.805 |   60 |        50 |   5247 |
| lastfm                            |                 1.274 |     0.689 |          0.969 |       0.984 |    3 |         2 |      6 |
| yahoo-music                       |                 1.203 |     0.636 |          0.684 |       0.76  |   28 |        13 |     21 |
| anime                             |                 1.198 |     0.701 |          0.665 |       0.824 |   33 |        14 |     20 |
| GoodReads                         |                 1.157 |     0.69  |          0.812 |       0.905 |   46 |        77 |   4932 |
| Amazon_Grocery_and_Gourmet_Food   |                 0.965 |     0.618 |          0.056 |       1.38  |   95 |        35 |   4876 |
| Behance                           |                 0.955 |     0.871 |          1.2   |       1.376 |   66 |        31 |    386 |
| Amazon_Movies_and_TV              |                 0.929 |     0.577 |          1.456 |       1.734 |   91 |        37 |   4500 |
| RentTheRunway                     |                 0.809 |    -0.201 |         -0.899 |       0.234 |   10 |         2 |      2 |
| RateBeer                          |                 0.684 |     0.368 |          0.417 |       0.502 |   29 |        62 |    127 |
| netflix                           |                 0.666 |     0.522 |          0.485 |       0.594 |   13 |        13 |     15 |
| mind                              |                 0.514 |    -0.656 |          0.198 |       0.349 |    8 |         3 |      3 |
| BeerAdvocate                      |                 0.472 |     0.439 |          0.447 |       0.552 |   18 |        22 |     37 |
| ta-feng                           |                 0.404 |     0.322 |          0.716 |       0.867 |   26 |        14 |     55 |
| ml-1m                             |                 0.279 |     0.677 |          0.602 |       0.736 |   17 |         8 |      7 |
| foursquare_TKY                    |                 0.22  |    -0.181 |          0.201 |       0.261 |   18 |         8 |     18 |
| Food                              |                 0.153 |     0.176 |         -0.459 |       0.458 |  112 |        53 |   8679 |
| tmall-buy                         |                 0.119 |    -0.454 |          0.457 |       0.792 |  141 |        55 |   5170 |
| Amazon_Electronics                |                 0.071 |    -0.362 |         -1.155 |       0.565 |   64 |        29 |   1701 |
| steam                             |                 0.07  |    -1.798 |         -0.202 |      -0.051 |   32 |        14 |     18 |
| Amazon_Clothing_Shoes_and_Jewelry |                 0.006 |    -1.196 |         -1.877 |       0.066 |   74 |        32 |   3051 |
