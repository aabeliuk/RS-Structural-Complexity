EXPLORATORY, NOT PRE-SPECIFIED. Predictors on the full 5-core data (arm 1 instances, built in step 1; no arm 1 training result is read) vs the study samples (400k, mean over seeds).

| dataset                         |   rows_full | sample_is_full   | main   |   sc_rmse_norm_binary_full |   sc_rmse_norm_binary |   d_spec_binary_full |   d_spec_binary |   log_best_mp_ndcg@10 |
|:--------------------------------|------------:|:-----------------|:-------|---------------------------:|----------------------:|---------------------:|----------------:|----------------------:|
| Amazon_Digital_Music            |           0 | True             | False  |                   nan      |              nan      |             nan      |        nan      |              nan      |
| Amazon_Health_and_Personal_Care |           0 | True             | False  |                   nan      |              nan      |             nan      |        nan      |              nan      |
| BeerAdvocate                    |     1461753 | False            | True   |                     1.0698 |                1.1773 |               3.7362 |          1.8524 |                0.4719 |
| Behance                         |      687070 | False            | True   |                     1.0538 |                1.0703 |               1.2748 |          0.8165 |                0.9549 |
| Food                            |      555618 | False            | True   |                     1.0749 |                1.0851 |               0.3389 |          0.2946 |                0.153  |
| KDD2010-algebra2006_2007        |       40349 | True             | False  |                   nan      |              nan      |             nan      |        nan      |              nan      |
| ModCloth                        |       15798 | True             | False  |                   nan      |              nan      |             nan      |        nan      |              nan      |
| RentTheRunway                   |       42380 | True             | True   |                     1.1073 |                1.1073 |               0.1146 |          0.1146 |                0.8085 |
| book-crossing                   |      585579 | False            | True   |                     1.0885 |                1.1094 |               0.4943 |          0.4444 |                1.3485 |
| douban                          |      967682 | False            | False  |                   nan      |              nan      |             nan      |        nan      |              nan      |
| epinions                        |           0 | True             | False  |                   nan      |              nan      |             nan      |        nan      |              nan      |
| lastfm                          |       71355 | True             | True   |                     1.1998 |                1.1998 |               0.5861 |          0.5861 |                1.2741 |
| ml-1m                           |      999611 | False            | True   |                     1.1048 |                1.1663 |               4.0916 |          2.4377 |                0.2793 |
| pinterest                       |     1407635 | False            | True   |                     1.0181 |                1.0237 |               2.9117 |          1.3249 |                2.4706 |
| steam                           |      312642 | True             | True   |                     1.1874 |                1.1874 |               1.4457 |          1.4457 |                0.0699 |
| foursquare_TKY                  |      128530 | True             | False  |                     1.1407 |                1.1407 |               0.4437 |          0.4437 |              nan      |
| retailrocket-view               |      240938 | True             | False  |                     1.0903 |                1.0903 |               0.2423 |          0.2423 |              nan      |
| ta-feng                         |      709356 | False            | False  |                     1.0567 |                1.0654 |               1.5459 |          1.021  |              nan      |
| mind                            |      153802 | True             | False  |                     1.2099 |                1.2099 |               1.0961 |          1.0961 |              nan      |

| predictor          | datasets                | full_vs_sample             | full_vs_primary_target                               | sample_vs_primary_target (same datasets)             |
|:-------------------|:------------------------|:---------------------------|:-----------------------------------------------------|:-----------------------------------------------------|
| RMSE_SC normalised | all arm 1 datasets (13) | +0.841 [+0.38, +0.99] n=13 | targets not yet available (additions still training) | targets not yet available (additions still training) |
| RMSE_SC normalised | main datasets (9)       | +0.783 [+0.08, +1.00] n=9  | -0.333 [-0.95, +0.53] n=9                            | -0.350 [-0.95, +0.50]                                |
| RMSE_SC normalised | main, sampled only (6)  | +0.657 [-0.60, +1.00] n=6  | -0.543 [-1.00, +0.60] n=6                            | -0.486 [-1.00, +0.81]                                |
| d_spec             | all arm 1 datasets (13) | +0.962 [+0.76, +1.00] n=13 | targets not yet available (additions still training) | targets not yet available (additions still training) |
| d_spec             | main datasets (9)       | +0.983 [+0.82, +1.00] n=9  | -0.100 [-0.84, +0.68] n=9                            | -0.233 [-0.84, +0.64]                                |
| d_spec             | main, sampled only (6)  | +1.000 [+1.00, +1.00] n=6  | +0.029 [-1.00, +1.00] n=6                            | +0.029 [-1.00, +1.00]                                |
