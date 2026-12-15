EXPERIMENT 5 (pre-specified, EXP5_DESIGN.md 776c109).

H11 (benchmark discrimination), 30 datasets, one-sided Spearman, Holm over two

| outcome   |    rho |   ci_lo |   ci_hi |   p_one_sided |   partial_gini | partial_gini_ci   |   partial_sparsity | partial_sparsity_ci   |   p_holm | supported   |
|:----------|-------:|--------:|--------:|--------------:|---------------:|:------------------|-------------------:|:----------------------|---------:|:------------|
| spread    | 0.3539 | -0.1151 |  0.7035 |        0.0275 |         0.1420 | [-0.29, +0.61]    |             0.4060 | [-0.06, +0.74]        |   0.0275 | True        |
| n_beat    | 0.7885 |  0.5569 |  0.8985 |        0.0000 |         0.8209 | [+0.63, +0.91]    |             0.8124 | [+0.59, +0.92]        |   0.0000 | True        |

Per dataset:
| dataset                           |   metric |   spread |   n_beat |
|:----------------------------------|---------:|---------:|---------:|
| steam                             |   -1.768 |    0.829 |    4     |
| Amazon_Clothing_Shoes_and_Jewelry |   -1.248 |    0.891 |    0     |
| mind                              |   -0.661 |    0.24  |   12     |
| tmall-buy                         |   -0.448 |    0.421 |    1.333 |
| Amazon_Electronics                |   -0.361 |    0.424 |    3     |
| RentTheRunway                     |   -0.266 |    0.413 |   12     |
| foursquare_TKY                    |   -0.203 |    0.159 |   10     |
| Food                              |    0.173 |    0.319 |    6     |
| ta-feng                           |    0.299 |    0.143 |    9     |
| book-crossing                     |    0.303 |    0.419 |   13     |
| RateBeer                          |    0.373 |    0.287 |   13     |
| BeerAdvocate                      |    0.443 |    0.154 |   12.667 |
| netflix                           |    0.518 |    0.252 |   12     |
| Amazon_Movies_and_TV              |    0.55  |    0.244 |   14     |
| yahoo-music                       |    0.643 |    0.25  |   14.333 |
| ml-1m                             |    0.677 |    0.076 |   13.667 |
| GoodReads                         |    0.691 |    0.329 |   13.333 |
| anime                             |    0.707 |    0.238 |   14.667 |
| Amazon_Grocery_and_Gourmet_Food   |    0.711 |    0.371 |   12     |
| lastfm                            |    0.735 |    0.412 |   14     |
| Behance                           |    0.867 |    0.306 |   13.667 |
| Alibaba-iFashion                  |    0.927 |    0.637 |   13     |
| Amazon_Books                      |    0.948 |    0.57  |   14     |
| retailrocket-view                 |    1.135 |    1.133 |   13     |
| Twitch-100k                       |    1.358 |    0.445 |   14     |
| gowalla                           |    1.622 |    0.564 |   14     |
| KGRec-music                       |    1.643 |    0.626 |   13.333 |
| yelp2022                          |    1.886 |    0.48  |   14.333 |
| pinterest                         |    2.064 |    0.603 |   14.333 |
| DianPing                          |    2.671 |    1.04  |   14     |

H12 (subsample check), 20 datasets. Check: 400k seed-0 metric recomputed vs stored, max |diff| 0.0e+00

| test                                       | estimate                                      |   p_one_sided |   p_holm | supported   |
|:-------------------------------------------|:----------------------------------------------|--------------:|---------:|:------------|
| sign test, metric(400k) - metric(100k) > 0 | 18/20 positive; mean diff -inf [+nan, +0.531] |        0.0002 |   0.0004 | True        |
| Spearman(d metric, d gain)                 | +0.683 [+0.27, +0.91]                         |        0.0005 |   0.0005 | True        |

Full size (descriptive, 9 datasets): metric(full) - metric(400k) mean +0.057, positive on 6/9; gain(full) - gain(400k) mean +0.058

Per dataset:
| dataset                         |    100k |   400k |    full |   gain_100k |   gain_400k |   gain_full |   d_metric |   d_gain |
|:--------------------------------|--------:|-------:|--------:|------------:|------------:|------------:|-----------:|---------:|
| Amazon_Books                    |   0.206 |  1.019 | nan     |       0.807 |       1.905 |     nan     |      0.813 |    1.098 |
| Amazon_Grocery_and_Gourmet_Food |  -0.503 |  0.673 | nan     |      -0.082 |       0.965 |     nan     |      1.176 |    1.047 |
| Amazon_Movies_and_TV            |  -0.104 |  0.567 | nan     |       0.176 |       0.929 |     nan     |      0.671 |    0.753 |
| BeerAdvocate                    |  -0.037 |  0.411 |   0.568 |       0.271 |       0.472 |       0.497 |      0.448 |    0.201 |
| Behance                         |   0.252 |  0.836 |   0.911 |       0.319 |       0.955 |       1.055 |      0.583 |    0.636 |
| DianPing                        | inf     |  2.79  | nan     |       3.907 |       3.547 |     nan     |   -inf     |   -0.36  |
| Food                            |  -0.134 |  0.157 |   0.217 |      -0.033 |       0.153 |       0.203 |      0.292 |    0.186 |
| GoodReads                       |   0.38  |  0.679 | nan     |       0.523 |       1.157 |     nan     |      0.299 |    0.635 |
| RateBeer                        |   0.07  |  0.41  | nan     |       0.109 |       0.684 |     nan     |      0.34  |    0.575 |
| RentTheRunway                   |  -0.398 | -0.266 |  -0.266 |       0.534 |       0.809 |       0.809 |      0.133 |    0.274 |
| Twitch-100k                     |   1.175 |  1.414 | nan     |       1.205 |       1.413 |     nan     |      0.239 |    0.209 |
| anime                           |   0.174 |  0.708 | nan     |       0.39  |       1.198 |     nan     |      0.535 |    0.807 |
| book-crossing                   |  -0.03  |  0.291 |   0.374 |       0.004 |       1.349 |       1.552 |      0.322 |    1.345 |
| lastfm                          |   0.757 |  0.735 |   0.735 |       1.169 |       1.274 |       1.278 |     -0.022 |    0.105 |
| ml-1m                           |   0.195 |  0.668 |   0.73  |      -0.027 |       0.279 |       0.248 |      0.473 |    0.306 |
| netflix                         |   0.135 |  0.527 | nan     |       0.24  |       0.666 |     nan     |      0.392 |    0.426 |
| pinterest                       |   1.65  |  2.157 |   2.233 |       2.33  |       2.471 |       2.64  |      0.506 |    0.14  |
| steam                           |  -1.861 | -1.768 |  -1.768 |       0.11  |       0.07  |       0.07  |      0.093 |   -0.04  |
| yahoo-music                     |   0.202 |  0.619 | nan     |       0.766 |       1.203 |     nan     |      0.417 |    0.437 |
| yelp2022                        |   1.201 |  1.853 | nan     |       1.163 |       1.689 |     nan     |      0.652 |    0.526 |

H13 (natural noise)
Qualifying datasets (1-5 star scale, stored scores): 7 -> ['Amazon_Books', 'Amazon_Grocery_and_Gourmet_Food', 'Amazon_Movies_and_TV', 'DianPing', 'ml-1m', 'netflix', 'yelp2022']
Excluded: BeerAdvocate (no ratings in the training file); Behance (no ratings in the training file); Food (scale 0-5); GoodReads (scale 0-5); RateBeer (no ratings in the training file); RentTheRunway (scale 2-10); Twitch-100k (no ratings in the training file); anime (scale -1-10); book-crossing (scale 0-10); lastfm (no ratings in the training file); pinterest (no ratings in the training file); steam (no ratings in the training file); yahoo-music (scale 0-255)

| test               |   n |   estimate |   ci_lo |   ci_hi |   p_one_sided | supported   |
|:-------------------|----:|-----------:|--------:|--------:|--------------:|:------------|
| mean AUC(SC) > 0.5 |   7 |     0.5580 |  0.5338 |  0.5797 |        0.0026 | True        |

Per dataset AUC (descriptive baselines; higher score = noise):
| dataset                         |   share_noise |     SC |   SVD_heldout |   SVD_insample |   CE_loss |    Sim |   popularity |
|:--------------------------------|--------------:|-------:|--------------:|---------------:|----------:|-------:|-------------:|
| Amazon_Books                    |        0.0661 | 0.5221 |        0.5221 |         0.5114 |    0.5401 | 0.5415 |       0.5115 |
| Amazon_Grocery_and_Gourmet_Food |        0.1032 | 0.542  |        0.5417 |         0.549  |    0.5376 | 0.4731 |       0.5293 |
| Amazon_Movies_and_TV            |        0.098  | 0.503  |        0.5015 |         0.5079 |    0.5305 | 0.5195 |       0.5259 |
| DianPing                        |        0.0561 | 0.5734 |        0.5729 |         0.5799 |    0.5571 | 0.4881 |       0.5418 |
| ml-1m                           |        0.1565 | 0.5822 |        0.5809 |         0.5759 |    0.5981 | 0.6295 |       0.648  |
| netflix                         |        0.1438 | 0.5927 |        0.593  |         0.5474 |    0.5828 | 0.5808 |       0.557  |
| yelp2022                        |        0.1483 | 0.5907 |        0.5898 |         0.6054 |    0.5766 | 0.4376 |       0.5776 |

Mean AUC per score and SC minus each (paired, bootstrap):
  SVD_heldout: mean AUC 0.5574; SC - SVD_heldout +0.0006 [+0.0002, +0.0011]
  SVD_insample: mean AUC 0.5538; SC - SVD_insample +0.0042 [-0.0076, +0.0200]
  CE_loss: mean AUC 0.5604; SC - CE_loss -0.0024 [-0.0148, +0.0099]
  Sim: mean AUC 0.5243; SC - Sim +0.0337 [-0.0135, +0.0874]
  popularity: mean AUC 0.5559; SC - popularity +0.0022 [-0.0259, +0.0242]
