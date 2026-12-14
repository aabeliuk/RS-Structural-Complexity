EXPLORATORY. Readouts on the Experiment 3 rewired matrices (20 main datasets x 6 levels), EASE target with the recomputed most-popular reference.

k = 200 datasets (8 densest by seed-0 sparsity): ['ml-1m', 'netflix', 'anime', 'lastfm', 'yahoo-music', 'RateBeer', 'BeerAdvocate', 'GoodReads'] 

|   k | score                           |   n | rho_target              | target_neg_pos   | rho_q                   | q_neg_pos   |   shift_q0_to_q1_in_between_SD |
|----:|:--------------------------------|----:|:------------------------|:-----------------|:------------------------|:------------|-------------------------------:|
|  50 | plain_raw                       |  20 | +0.891 [+0.806, +0.957] | 0/20             | -0.920 [-0.966, -0.854] | 20/0        |                          -0.63 |
|  50 | plain_log                       |  20 | +0.903 [+0.794, +0.980] | 0/20             | -0.929 [-0.986, -0.834] | 20/0        |                          -1.62 |
|  50 | corrected_raw                   |  20 | +0.883 [+0.794, +0.951] | 0/20             | -0.911 [-0.966, -0.837] | 20/0        |                          -0.61 |
|  50 | corrected_log                   |  20 | +0.900 [+0.783, +0.980] | 0/20             | -0.926 [-0.986, -0.826] | 20/0        |                          -1.6  |
|  50 | correction_only_raw             |  20 | +0.706 [+0.494, +0.860] | 1/19             | -0.723 [-0.869, -0.506] | 19/1        |                          -0.44 |
|  50 | correction_only_log             |  20 | +0.877 [+0.817, +0.931] | 0/20             | -0.903 [-0.946, -0.851] | 20/0        |                          -1.43 |
|  50 | pop_raw                         |  20 | -0.162 [-0.506, +0.204] | 11/9             | +0.171 [-0.207, +0.517] | 8/12        |                           0.04 |
|  50 | sc_rmse_raw (stored predictor)  |  20 | -0.914 [-0.963, -0.851] | 20/0             | +0.951 [+0.911, +0.983] | 0/20        |                           0.56 |
|  50 | svd_rmse (stored predictor)     |  20 | -0.831 [-0.929, -0.709] | 19/1             | +0.863 [+0.746, +0.949] | 1/19        |                           0.33 |
|  50 | sc_rmse_norm (stored predictor) |  20 | -0.434 [-0.734, -0.086] | 15/5             | +0.463 [+0.108, +0.769] | 5/15        |                           0.03 |
| 200 | plain_raw                       |   8 | +0.907 [+0.779, +0.986] | 0/8              | -0.979 [-1.000, -0.957] | 8/0         |                          -2.77 |
| 200 | plain_log                       |   8 | +0.914 [+0.786, +0.986] | 0/8              | -0.986 [-1.000, -0.971] | 8/0         |                          -4.86 |
| 200 | corrected_raw                   |   8 | +0.907 [+0.779, +0.986] | 0/8              | -0.979 [-1.000, -0.957] | 8/0         |                          -2.25 |
| 200 | corrected_log                   |   8 | +0.914 [+0.786, +0.986] | 0/8              | -0.986 [-1.000, -0.971] | 8/0         |                          -7.5  |
| 200 | correction_only_raw             |   8 | +0.771 [+0.671, +0.879] | 0/8              | -0.829 [-0.921, -0.736] | 8/0         |                          -1.41 |
| 200 | correction_only_log             |   8 | +0.871 [+0.764, +0.957] | 0/8              | -0.907 [-0.957, -0.850] | 8/0         |                          -2.74 |
| 200 | pop_raw                         |   8 | -0.057 [-0.629, +0.521] | 4/4              | +0.021 [-0.572, +0.621] | 4/4         |                           0.09 |

Paired differences in within-dataset Spearman with the target (bootstrap over datasets):
  k = 50, corrected - plain (raw): -0.009 [-0.026, +0.000], n = 20
  k = 50, corrected - plain (log): -0.003 [-0.009, +0.000], n = 20
  k = 200, corrected - plain (raw): +0.000 [+0.000, +0.000], n = 8
  k = 200, corrected - plain (log): +0.000 [+0.000, +0.000], n = 8
  k = 50, plain_log - (-raw RMSE_SC) [sign-aligned]: -0.011 [-0.080, +0.037], n = 20
  k = 50, corrected_log - (-raw RMSE_SC) [sign-aligned]: -0.014 [-0.089, +0.037], n = 20
  k = 50, correction_only_log - (-raw RMSE_SC) [sign-aligned]: -0.037 [-0.100, +0.029], n = 20
  k = 50, plain_raw - (-raw RMSE_SC) [sign-aligned]: -0.023 [-0.063, +0.009], n = 20
  k = 50, corrected_raw - (-raw RMSE_SC) [sign-aligned]: -0.031 [-0.077, +0.006], n = 20
