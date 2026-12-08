EXPERIMENT 2, PART A (pre-specified). 100 scoring jobs.

Alignment checks (all jobs): users unchanged True | rows unchanged True | no duplicate pairs True | injected items not in the user's validation/test True | labels seen by any score False | columns seen: {'user_id,item_id,timestamp', 'user_id,item_id'}
Injected share per condition: {'pop_r10': {'min': 0.073, 'max': 0.1038}, 'pop_r20': {'min': 0.1969, 'max': 0.2223}, 'pop_r30': {'min': 0.3001, 'max': 0.3087}, 'uni_r20': {'min': 0.1969, 'max': 0.2223}} 

PRIMARY (r = 0.2, popularity-proportional noise, 20 datasets)

| hypothesis                                         |   estimate |   ci_lo |   ci_hi |      p |   p_holm | supported   |   datasets_above |
|:---------------------------------------------------|-----------:|--------:|--------:|-------:|---------:|:------------|-----------------:|
| H3: SC detects noise (mean AUC > 0.5)              |     0.6813 |  0.6415 |  0.7215 | 0.0000 |   0.0000 | True        |               20 |
| H4: SC beats SVD-heldout (mean AUC difference > 0) |     0.0035 |  0.0014 |  0.0059 | 0.0073 |   0.0073 | True        |               14 |

Per-dataset AUC, r = 0.2 popularity noise

| dataset                         |    SC |   SVD_heldout |   SVD_insample |   Sim |   popularity |   BPR_loss |   CE_loss |   Random |
|:--------------------------------|------:|--------------:|---------------:|------:|-------------:|-----------:|----------:|---------:|
| Amazon_Books                    | 0.652 |         0.652 |          0.529 | 0.590 |        0.476 |      0.564 |     0.571 |    0.501 |
| Amazon_Grocery_and_Gourmet_Food | 0.564 |         0.564 |          0.522 | 0.532 |        0.483 |      0.515 |     0.508 |    0.500 |
| Amazon_Movies_and_TV            | 0.585 |         0.583 |          0.519 | 0.578 |        0.480 |      0.543 |     0.548 |    0.500 |
| BeerAdvocate                    | 0.694 |         0.687 |          0.624 | 0.632 |        0.568 |      0.629 |     0.676 |    0.502 |
| Behance                         | 0.640 |         0.641 |          0.560 | 0.630 |        0.502 |      0.577 |     0.608 |    0.501 |
| DianPing                        | 0.717 |         0.717 |          0.568 | 0.604 |        0.460 |      0.587 |     0.640 |    0.497 |
| Food                            | 0.558 |         0.560 |          0.528 | 0.539 |        0.483 |      0.546 |     0.551 |    0.500 |
| GoodReads                       | 0.716 |         0.715 |          0.629 | 0.703 |        0.516 |      0.630 |     0.671 |    0.499 |
| RateBeer                        | 0.719 |         0.701 |          0.610 | 0.678 |        0.592 |      0.618 |     0.679 |    0.498 |
| RentTheRunway                   | 0.551 |         0.550 |          0.513 | 0.544 |        0.478 |      0.512 |     0.498 |    0.502 |
| Twitch-100k                     | 0.775 |         0.774 |          0.626 | 0.661 |        0.488 |      0.702 |     0.740 |    0.499 |
| anime                           | 0.744 |         0.741 |          0.704 | 0.640 |        0.563 |      0.670 |     0.714 |    0.501 |
| book-crossing                   | 0.587 |         0.589 |          0.542 | 0.563 |        0.494 |      0.558 |     0.579 |    0.499 |
| lastfm                          | 0.734 |         0.721 |          0.618 | 0.814 |        0.518 |      0.701 |     0.706 |    0.500 |
| ml-1m                           | 0.763 |         0.759 |          0.726 | 0.630 |        0.585 |      0.675 |     0.724 |    0.500 |
| netflix                         | 0.723 |         0.717 |          0.674 | 0.623 |        0.598 |      0.645 |     0.688 |    0.497 |
| pinterest                       | 0.862 |         0.859 |          0.727 | 0.812 |        0.494 |      0.784 |     0.784 |    0.497 |
| steam                           | 0.515 |         0.506 |          0.529 | 0.525 |        0.523 |      0.516 |     0.513 |    0.500 |
| yahoo-music                     | 0.742 |         0.736 |          0.710 | 0.668 |        0.584 |      0.672 |     0.709 |    0.500 |
| yelp2022                        | 0.783 |         0.781 |          0.609 | 0.631 |        0.484 |      0.669 |     0.708 |    0.500 |

SECONDARY: mean AUC per score and SC minus each score (paired), bootstrap 95% CI

| condition   | score        |   mean_auc |   auc_ci_lo |   auc_ci_hi |   SC_minus_score |   diff_ci_lo |   diff_ci_hi |   SC_better_in |
|:------------|:-------------|-----------:|------------:|------------:|-----------------:|-------------:|-------------:|---------------:|
| pop_r20     | SC           |      0.681 |       0.642 |       0.722 |          nan     |      nan     |      nan     |        nan     |
| pop_r20     | SVD_heldout  |      0.678 |       0.639 |       0.718 |            0.004 |        0.001 |        0.006 |         14.000 |
| pop_r20     | SVD_insample |      0.603 |       0.572 |       0.635 |            0.078 |        0.056 |        0.100 |         19.000 |
| pop_r20     | Sim          |      0.630 |       0.597 |       0.666 |            0.051 |        0.027 |        0.075 |         18.000 |
| pop_r20     | popularity   |      0.518 |       0.500 |       0.539 |            0.163 |        0.124 |        0.202 |         19.000 |
| pop_r20     | BPR_loss     |      0.616 |       0.584 |       0.648 |            0.066 |        0.052 |        0.080 |         19.000 |
| pop_r20     | CE_loss      |      0.641 |       0.603 |       0.677 |            0.041 |        0.031 |        0.051 |         20.000 |
| pop_r20     | Random       |      0.500 |       0.499 |       0.500 |            0.182 |        0.142 |        0.222 |         20.000 |
| pop_r10     | SC           |      0.697 |       0.648 |       0.744 |          nan     |      nan     |      nan     |        nan     |
| pop_r10     | SVD_heldout  |      0.694 |       0.646 |       0.740 |            0.003 |        0.001 |        0.005 |         15.000 |
| pop_r10     | SVD_insample |      0.603 |       0.561 |       0.645 |            0.093 |        0.067 |        0.119 |         19.000 |
| pop_r10     | Sim          |      0.651 |       0.612 |       0.692 |            0.046 |        0.020 |        0.071 |         16.000 |
| pop_r10     | popularity   |      0.515 |       0.497 |       0.536 |            0.181 |        0.135 |        0.225 |         19.000 |
| pop_r10     | BPR_loss     |      0.629 |       0.587 |       0.670 |            0.068 |        0.050 |        0.084 |         19.000 |
| pop_r10     | CE_loss      |      0.664 |       0.621 |       0.706 |            0.032 |        0.020 |        0.043 |         19.000 |
| pop_r10     | Random       |      0.501 |       0.500 |       0.502 |            0.196 |        0.147 |        0.243 |         19.000 |
| pop_r30     | SC           |      0.647 |       0.610 |       0.683 |          nan     |      nan     |      nan     |        nan     |
| pop_r30     | SVD_heldout  |      0.644 |       0.608 |       0.680 |            0.003 |        0.001 |        0.005 |         12.000 |
| pop_r30     | SVD_insample |      0.583 |       0.555 |       0.611 |            0.064 |        0.044 |        0.084 |         19.000 |
| pop_r30     | Sim          |      0.604 |       0.576 |       0.633 |            0.043 |        0.021 |        0.065 |         17.000 |
| pop_r30     | popularity   |      0.521 |       0.503 |       0.542 |            0.125 |        0.091 |        0.162 |         19.000 |
| pop_r30     | BPR_loss     |      0.590 |       0.563 |       0.617 |            0.057 |        0.042 |        0.071 |         19.000 |
| pop_r30     | CE_loss      |      0.613 |       0.580 |       0.644 |            0.034 |        0.023 |        0.045 |         18.000 |
| pop_r30     | Random       |      0.500 |       0.499 |       0.500 |            0.147 |        0.110 |        0.183 |         20.000 |
| uni_r20     | SC           |      0.765 |       0.723 |       0.804 |          nan     |      nan     |      nan     |        nan     |
| uni_r20     | SVD_heldout  |      0.756 |       0.714 |       0.794 |            0.009 |        0.005 |        0.014 |         20.000 |
| uni_r20     | SVD_insample |      0.711 |       0.672 |       0.752 |            0.054 |        0.023 |        0.081 |         16.000 |
| uni_r20     | Sim          |      0.614 |       0.529 |       0.699 |            0.151 |        0.088 |        0.211 |         15.000 |
| uni_r20     | popularity   |      0.755 |       0.719 |       0.792 |            0.010 |       -0.032 |        0.051 |         10.000 |
| uni_r20     | BPR_loss     |      0.716 |       0.686 |       0.747 |            0.049 |        0.014 |        0.084 |         16.000 |
| uni_r20     | CE_loss      |      0.737 |       0.709 |       0.762 |            0.028 |        0.004 |        0.051 |         15.000 |
| uni_r20     | Random       |      0.500 |       0.499 |       0.500 |            0.265 |        0.223 |        0.304 |         20.000 |

Precision among the top r fraction (mean over datasets; chance = r)

| condition   |    SC |   SVD_heldout |   SVD_insample |   Sim |   popularity |   BPR_loss |   CE_loss |   Random |
|:------------|------:|--------------:|---------------:|------:|-------------:|-----------:|----------:|---------:|
| pop_r10     | 0.285 |         0.272 |          0.171 | 0.217 |        0.080 |      0.187 |     0.220 |    0.094 |
| pop_r20     | 0.386 |         0.381 |          0.301 | 0.324 |        0.204 |      0.306 |     0.332 |    0.205 |
| pop_r30     | 0.439 |         0.436 |          0.382 | 0.392 |        0.314 |      0.382 |     0.405 |    0.302 |
| uni_r20     | 0.450 |         0.431 |          0.417 | 0.312 |        0.427 |      0.401 |     0.413 |    0.204 |

Seconds per score and dataset (mean over the 5 conditions; median and max over datasets)

|                |   median_s |   max_s | max_dataset                     |
|:---------------|-----------:|--------:|:--------------------------------|
| SC+SVD_heldout |      225.0 |   362.2 | Amazon_Grocery_and_Gourmet_Food |
| SVD_insample   |        6.1 |     9.6 | Amazon_Movies_and_TV            |
| Sim            |       10.4 |    36.2 | RateBeer                        |
| popularity     |        0.1 |     0.4 | Amazon_Movies_and_TV            |
| BPR_loss       |       59.0 |    72.6 | Twitch-100k                     |
| CE_loss        |       49.9 |    58.0 | DianPing                        |
| Random         |        0.0 |     0.0 | Twitch-100k                     |

Total CPU time of the scoring: 9.6 h
