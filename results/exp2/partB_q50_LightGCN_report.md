  return np.nanmean(a, axis, out=out, keepdims=keepdims)
  f'mean {floor.mean():.4f}, max {floor.max():.4f} ({floor.idxmax()}); "beats_random_beyond_floor" counts '
EXPERIMENT 2, PART B: LightGCN, keep 50% per user; 20 datasets; RPA on test NDCG@10 (full = main-study run).

H6 (pre-specified): RPA(SC-Low) - RPA(Random) = +0.1112 [+0.0347, +0.1841]; supported: True; SC-Low better than Random on 15 of 20 datasets

| rule      |   n |   mean_RPA |   ci_lo |   ci_hi |   median_RPA |   beats_random_in |   beats_random_beyond_floor |   SC_low_minus_rule |   diff_ci_lo |   diff_ci_hi |   SC_low_better_in |
|:----------|----:|-----------:|--------:|--------:|-------------:|------------------:|----------------------------:|--------------------:|-------------:|-------------:|-------------------:|
| SC_low    |  20 |    -0.2051 | -0.2850 | -0.1348 |      -0.1764 |           15.0000 |                      0.0000 |            nan      |     nan      |     nan      |           nan      |
| SVDho_low |  20 |    -0.1950 | -0.2598 | -0.1360 |      -0.1657 |           14.0000 |                      0.0000 |             -0.0101 |      -0.0683 |       0.0345 |            11.0000 |
| Sim       |  20 |    -0.1080 | -0.1802 | -0.0249 |      -0.1360 |           17.0000 |                      0.0000 |             -0.0971 |      -0.1936 |      -0.0057 |             6.0000 |
| Random    |  20 |    -0.3162 | -0.3710 | -0.2610 |      -0.3137 |          nan      |                    nan      |              0.1112 |       0.0347 |       0.1841 |            15.0000 |

Random noise floor: SD of RPA across the 3 seeds, per dataset: median nan, mean nan, max nan (nan); "beats_random_beyond_floor" counts datasets where the rule exceeds Random by more than 2 x that SD.

Per dataset RPA:

| dataset                         |   SC_low |   SVDho_low |     Sim |   Random |   random_sd |
|:--------------------------------|---------:|------------:|--------:|---------:|------------:|
| Amazon_Books                    |  -0.2033 |     -0.2073 | -0.061  |  -0.3049 |         nan |
| Amazon_Grocery_and_Gourmet_Food |  -0.1277 |     -0.1418 | -0.4965 |  -0.3191 |         nan |
| Amazon_Movies_and_TV            |  -0.1931 |     -0.1733 | -0.1584 |  -0.2376 |         nan |
| BeerAdvocate                    |  -0.1219 |     -0.1368 | -0.1891 |  -0.3383 |         nan |
| Behance                         |  -0.3907 |     -0.4172 | -0.1325 |  -0.2914 |         nan |
| DianPing                        |  -0.3854 |     -0.2917 | -0.0625 |  -0.3542 |         nan |
| Food                            |  -0.1216 |     -0.1284 | -0.2635 |  -0.1284 |         nan |
| GoodReads                       |  -0.1597 |     -0.1455 | -0.1396 |  -0.406  |         nan |
| RateBeer                        |  -0.0541 |     -0.0956 | -0.0229 |  -0.4802 |         nan |
| RentTheRunway                   |   0.1698 |      0.1132 |  0.1321 |  -0.1698 |         nan |
| Twitch-100k                     |  -0.3636 |     -0.2727 | -0.1818 |  -0.202  |         nan |
| anime                           |  -0.6382 |     -0.209  | -0.1606 |  -0.4555 |         nan |
| book-crossing                   |  -0.2708 |     -0.4833 | -0.0583 |  -0.3083 |         nan |
| lastfm                          |  -0.4736 |     -0.5191 | -0.1456 |  -0.3807 |         nan |
| ml-1m                           |  -0.1977 |     -0.2166 | -0.1096 |  -0.5869 |         nan |
| netflix                         |  -0.1581 |     -0.1581 |  0.4152 |  -0.4038 |         nan |
| pinterest                       |  -0.0101 |     -0.0061 | -0.0061 |  -0.2343 |         nan |
| steam                           |  -0.032  |     -0.0825 | -0.0354 |  -0.0657 |         nan |
| yahoo-music                     |  -0.2233 |     -0.2165 | -0.1908 |  -0.4722 |         nan |
| yelp2022                        |  -0.1466 |     -0.1121 | -0.2931 |  -0.1853 |         nan |

