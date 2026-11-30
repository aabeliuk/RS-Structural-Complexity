# Approximation check: results

Run of `approximation_check.py` on the server, following
`APPROXIMATION_CHECK_HANDOFF.md`. Full run finished 2026-11-27 11:01 (-0300); log in
`results/approximation_check.log`. Numbers only.

Default setting: p = 0.1, alpha = 0.7, k = 50 (capped, see below), seeds 42/43/44.
1080 runs in `results/approximation_check.csv`.

## Datasets run and skipped

Run: 26 real + 4 synthetic (`synthetic_noise_0.0`, `_1.0`, `_3.0`, `synthetic_random`).

Skipped:

| dataset | reason |
|---|---|
| Amazon_Digital_Music | too small after preprocessing: 14 users x 3 items, 15 interactions; rank cap k = 0 |

Preprocessing is `preprocess_data_balanced` from `run_experiments.py` (no uniform
fallback), target 100,000 interactions, with `min_items = 500` active.

Datasets that kept fewer than 100,000 interactions (shortfall printed by the
preprocessing): Amazon_Health_and_Personal_Care 1,066; lastfm 71,373; ModCloth
2,903; pinterest 64,810; epinions 1,421; RentTheRunway 14,862; GoodReads 98,001.

## Preprocessing: datasets changed by `min_items = 500`

`preprocess_data_balanced` now raises the density-based item target to 500 when it
is lower. Seven datasets hit the floor (not four). "Items before" is the
density-based target printed in the WARNING line; for the six datasets also in the
root `structural_metrics.csv`, it equals the `n_items` there (old preprocessing).
"Items after" is the final subsample. douban and jester have fewer than 500 items
available after filtering, so they stay below 500.

| dataset | items before | items after | users after | interactions after |
|---|---|---|---|---|
| anime | 109 | 500 | 784 | 100,000 |
| mind | 211 | 500 | 754 | 100,000 |
| ml-1m | 341 | 500 | 604 | 100,000 |
| netflix | 17 | 500 | 459 | 100,000 |
| yahoo-music | 34 | 500 | 1,159 | 100,000 |
| douban | 4 | 28 | 4,924 | 100,000 |
| jester | 2 | 100 | 1,775 | 100,000 |

jester was not in the previous dataset list, so it has no earlier preprocessing to
compare against.

## Rank k actually used

`single_run` uses k = min(k_requested, min(n_users, n_items) // 4). At the default
(k_requested = 50) the k recorded in the summary equals this formula for all 30
datasets.

Datasets with k < 50 at the default setting:

| dataset | n_users | n_items | k |
|---|---|---|---|
| Amazon_Health_and_Personal_Care | 169 | 166 | 41 |
| ModCloth | 235 | 179 | 44 |
| jester | 1,775 | 100 | 25 |
| douban | 4,924 | 28 | 7 |

All others use k = 50 (see the per-dataset table below).

Effect on the k sweep (requested 10, 25, 100; distinct k values after capping):
douban runs only k = 7 (its k = 10/25/100 log lines are the same run); jester has
no k = 100; k = 100 is capped to 84 (GoodReads), 80 (RateBeer), 53 (epinions),
41 (Amazon_Health_and_Personal_Care), 44 (ModCloth).

## Headline (as printed at the end of the run; all 30 datasets incl. synthetic)

```
Headline (default configuration, mean over seeds):
  datasets: 30 (26 real, 4 synthetic)
  sin(theta): V median 0.353 (max 0.554), U median 0.350 (max 0.508)
  alignment |v_i.v_i^P|: leading median 0.967, rest median 0.364
  off-diagonal share of U^T M V: median 3.80%, max 9.29%
  relative error, uncorrected: median 1.390%, max 5.157%
  relative error, corrected:   median 2.638%, max 9.667%
  Spearman sin(theta) V vs RMSE_SC: 0.298; vs d_spec: 0.519
  Spearman d_spec vs exact shift: 0.419
  Spearman RMSE_SC (sigma_tilde) vs RMSE_SC (exact sigma): 1.000
```

## Per-dataset table, default setting

Mean over seeds (`sweep == 'default'` in `results/approximation_check_summary.csv`).

| dataset | n_users | n_items | k | sin_theta_mean | sin_theta_u_mean | align_v_top | align_v_rest | offdiag_share | rel_err_uncorrected_mean | rel_err_corrected_mean | d_spec | d_spec_exact | rmse_sc | rmse_sc_exact_sigma |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Amazon_Books | 4258 | 11665 | 50 | 0.222 | 0.153 | 0.952 | 0.621 | 1.56% | 1.64% | 1.63% | 0.469 | 1.041 | 1.024 | 1.023 |
| Amazon_Grocery_and_Gourmet_Food | 4998 | 9441 | 50 | 0.207 | 0.150 | 0.985 | 0.674 | 1.84% | 1.39% | 1.52% | 0.349 | 0.937 | 1.026 | 1.026 |
| Amazon_Health_and_Personal_Care | 169 | 166 | 41 | 0.249 | 0.230 | 0.966 | 0.363 | 8.83% | 0.89% | 2.04% | 0.357 | 0.173 | 2.070 | 2.077 |
| Amazon_Movies_and_TV | 4299 | 5836 | 50 | 0.217 | 0.163 | 0.986 | 0.706 | 2.01% | 1.39% | 1.56% | 0.442 | 0.966 | 1.029 | 1.028 |
| BeerAdvocate | 704 | 1546 | 50 | 0.517 | 0.468 | 0.902 | 0.188 | 5.09% | 1.68% | 7.34% | 1.319 | 0.447 | 1.289 | 1.299 |
| Behance | 2637 | 4982 | 50 | 0.394 | 0.341 | 0.961 | 0.335 | 4.46% | 3.94% | 4.58% | 0.359 | 0.762 | 1.132 | 1.132 |
| DianPing | 3181 | 4112 | 50 | 0.204 | 0.175 | 0.995 | 0.648 | 1.69% | 1.76% | 1.20% | 0.601 | 1.145 | 1.029 | 1.028 |
| Food | 2077 | 9642 | 50 | 0.218 | 0.115 | 0.974 | 0.718 | 1.65% | 1.39% | 1.90% | 0.613 | 1.273 | 1.050 | 1.050 |
| GoodReads | 338 | 691 | 50 | 0.412 | 0.334 | 0.968 | 0.317 | 9.29% | 2.57% | 6.47% | 3.532 | 1.765 | 2.034 | 2.074 |
| ModCloth | 235 | 179 | 44 | 0.230 | 0.258 | 0.975 | 0.394 | 8.29% | 0.79% | 1.54% | 0.393 | 0.228 | 1.845 | 1.849 |
| RateBeer | 323 | 1960 | 50 | 0.554 | 0.449 | 0.935 | 0.157 | 5.16% | 1.07% | 9.67% | 2.001 | 0.326 | 1.472 | 1.499 |
| RentTheRunway | 1126 | 1754 | 50 | 0.260 | 0.227 | 0.984 | 0.514 | 3.10% | 0.92% | 1.78% | 0.655 | 0.713 | 1.079 | 1.078 |
| Twitch-100k | 3118 | 4894 | 50 | 0.359 | 0.343 | 0.990 | 0.423 | 3.31% | 5.16% | 3.46% | 0.556 | 0.949 | 1.087 | 1.087 |
| anime | 784 | 500 | 50 | 0.360 | 0.383 | 0.918 | 0.270 | 3.84% | 0.82% | 2.86% | 4.821 | 2.000 | 1.303 | 1.306 |
| book-crossing | 2024 | 7585 | 50 | 0.381 | 0.283 | 0.963 | 0.355 | 4.14% | 2.29% | 4.85% | 1.912 | 1.939 | 1.148 | 1.149 |
| douban | 4924 | 28 | 7 | 0.124 | 0.341 | 1.000 | 0.942 | 1.42% | 0.53% | 0.18% | 1.758 | 1.765 | 1.411 | 1.411 |
| epinions | 685 | 215 | 50 | 0.249 | 0.301 | 0.953 | 0.286 | 7.60% | 0.69% | 1.59% | 0.245 | 0.114 | 1.362 | 1.364 |
| jester | 1775 | 100 | 25 | 0.348 | 0.508 | 0.999 | 0.455 | 4.62% | 2.56% | 2.01% | 10.091 | 7.442 | 1.519 | 1.527 |
| lastfm | 1869 | 2827 | 50 | 0.302 | 0.357 | 0.995 | 0.440 | 4.90% | 4.33% | 2.66% | 0.817 | 1.050 | 1.188 | 1.188 |
| mind | 754 | 500 | 50 | 0.470 | 0.498 | 0.980 | 0.344 | 6.14% | 3.44% | 6.16% | 1.572 | 0.954 | 1.513 | 1.534 |
| ml-1m | 604 | 500 | 50 | 0.347 | 0.357 | 0.994 | 0.340 | 3.55% | 0.92% | 2.84% | 2.625 | 1.047 | 1.300 | 1.305 |
| netflix | 459 | 500 | 50 | 0.396 | 0.390 | 0.895 | 0.203 | 3.76% | 0.56% | 3.75% | 2.650 | 0.520 | 1.378 | 1.388 |
| pinterest | 3469 | 665 | 50 | 0.357 | 0.450 | 0.966 | 0.364 | 4.35% | 2.68% | 2.71% | 0.672 | 0.643 | 1.220 | 1.221 |
| steam | 3897 | 2809 | 50 | 0.222 | 0.386 | 0.981 | 0.567 | 4.09% | 3.54% | 1.34% | 0.564 | 0.824 | 1.230 | 1.231 |
| yahoo-music | 1159 | 500 | 50 | 0.370 | 0.366 | 0.924 | 0.365 | 7.34% | 2.04% | 3.76% | 25.895 | 30.925 | 1.512 | 1.516 |
| yelp2022 | 3228 | 4557 | 50 | 0.231 | 0.213 | 0.973 | 0.571 | 1.85% | 1.39% | 1.36% | 0.825 | 1.074 | 1.031 | 1.031 |
| synthetic_noise_0.0 | 2000 | 1000 | 50 | 0.428 | 0.447 | 0.897 | 0.173 | 2.67% | 0.47% | 2.56% | 1.449 | 0.307 | 1.080 | 1.079 |
| synthetic_noise_1.0 | 2000 | 1000 | 50 | 0.434 | 0.452 | 0.814 | 0.163 | 2.68% | 0.28% | 2.62% | 1.281 | 0.158 | 1.080 | 1.078 |
| synthetic_noise_3.0 | 2000 | 1000 | 50 | 0.442 | 0.459 | 0.630 | 0.155 | 2.65% | 0.13% | 2.65% | 1.366 | 0.068 | 1.079 | 1.078 |
| synthetic_random | 2000 | 1000 | 50 | 0.447 | 0.465 | 0.556 | 0.147 | 2.62% | 0.13% | 2.66% | 1.426 | 0.067 | 1.081 | 1.080 |

## Dependence on p (median over the 26 real datasets, alpha = 0.7)

| p | sin_theta_mean | offdiag_share | d_spec | rmse_sc |
|---|---|---|---|---|
| 0.01 | 0.104 | 1.18% | 0.093 | 1.263 |
| 0.05 | 0.231 | 2.73% | 0.391 | 1.264 |
| 0.10 | 0.325 | 4.12% | 0.745 | 1.260 |
| 0.20 | 0.444 | 6.91% | 1.436 | 1.257 |
| 0.30 | 0.527 | 9.65% | 2.042 | 1.259 |
| 0.50 | 0.641 | 16.00% | 3.468 | 1.269 |

### Output of `python plot_distance_vs_p.py --label 3`

```
Median over real datasets:
      d_spec  rmse_sc  sin_theta_mean
p
0.01  0.0930   1.2630          0.1040
0.05  0.3910   1.2641          0.2309
0.10  0.7448   1.2596          0.3248
0.20  1.4361   1.2574          0.4444
0.30  2.0424   1.2587          0.5273
0.50  3.4683   1.2686          0.6405

log-log slope of d_spec in p (1 = linear): median 0.924, min 0.785, max 1.035

Spearman of the d_spec ranking at each p with the ranking at p = 0.1:
p
0.01    0.954
0.05    0.990
0.10    1.000
0.20    0.996
0.30    0.996
0.50    0.976

wrote plots/distance_vs_p.pdf/.png, results/distance_vs_p.csv, results/distance_vs_p_slopes.csv
```

## Corrected vs uncorrected error

Real datasets where `rel_err_corrected_mean > rel_err_uncorrected_mean` at the
default setting: 18 of 26.

## Spearman correlations across datasets, default setting

| | sin_theta_mean vs rmse_sc | sin_theta_mean vs d_spec |
|---|---|---|
| 26 real datasets | 0.452 | 0.529 |
| all 30 datasets (as in the Headline) | 0.298 | 0.519 |

## Changes to `approximation_check.py`

Committed in 375f977:
- Added `Amazon_Digital_Music`, `DianPing`, `jester` to `CONFIG['datasets']`
  (present under `dataset/`).
- Skip a dataset when `min(n_users, n_items) // 4 < 1` (rank cap k = 0) instead of
  crashing in `svds`.

No change to the perturbation logic in `approximation_check.py`. The same commit
also touched `structural_perturbation.py` (permuted-index list converted to an
(n, 2) array before concatenation) and added `min_items = 500` to
`run_experiments.py`.

## Things that looked wrong or worth noting

- A first full run crashed on Amazon_Digital_Music with
  `ValueError: k must be an integer satisfying 0 < k < min(A.shape)` in `svds`
  (log kept as `results/approximation_check.crashed.log`). Fixed by the skip above.
- Amazon_Health_and_Personal_Care, ModCloth, epinions and RentTheRunway keep only
  1,066 / 2,903 / 1,421 / 14,862 interactions after preprocessing.
- douban has 28 items after preprocessing, so k = 7 and the k sweep has one value.
- The per-run log lines print the requested k (e.g. `k=50` for douban), not the
  capped k; the CSVs record the capped k.
- In `plots/distance_vs_p.png` the dataset labels overlap and are clipped at the
  right edge, and the middle and right panels' y-axis labels overlap the panel to
  their left.
