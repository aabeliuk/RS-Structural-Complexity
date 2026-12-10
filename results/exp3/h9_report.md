EXPERIMENT 3, H9 (EASE; most-popular recomputed for each rewired file).

Target vs q (does the gain over most-popular fall with rewiring?): mean rho -0.957 [-0.991, -0.903]; negative on 20 of 20

PRIMARY (Holm over the three)

| test   | statistic                            |   estimate |   ci_lo |   ci_hi |      p |   p_holm | supported   |
|:-------|:-------------------------------------|-----------:|--------:|--------:|-------:|---------:|:------------|
| H7     | mean rho(q, normalised RMSE_SC)      |     0.4629 |  0.1085 |  0.7686 | 0.0144 |   0.0288 | True        |
| H8     | mean rho(q, d_spec)                  |    -0.5229 | -0.7486 | -0.2600 | 0.0006 |   0.0017 | True        |
| H9     | mean rho(normalised RMSE_SC, target) |    -0.4343 | -0.7344 | -0.0857 | 0.0188 |   0.0288 | True        |
H9 per dataset: negative on 15, positive on 5 of 20

Within-dataset tracking of the target, all predictors (H9 row = normalised RMSE_SC, recomputed reference)

| predictor          | reference                     |   mean_rho_with_target |   ci_lo |   ci_hi |   neg |   pos |
|:-------------------|:------------------------------|-----------------------:|--------:|--------:|------:|------:|
| normalised RMSE_SC | recomputed reference          |                 -0.434 |  -0.734 |  -0.086 |    15 |     5 |
| normalised RMSE_SC | q = 0 reference (sensitivity) |                 -0.450 |  -0.750 |  -0.097 |    15 |     5 |
| d_spec             | recomputed reference          |                  0.537 |   0.260 |   0.771 |     3 |    17 |
| d_spec             | q = 0 reference (sensitivity) |                  0.539 |   0.262 |   0.775 |     3 |    17 |
| SVD RMSE           | recomputed reference          |                 -0.831 |  -0.929 |  -0.709 |    19 |     1 |
| SVD RMSE           | q = 0 reference (sensitivity) |                 -0.847 |  -0.937 |  -0.728 |    19 |     1 |
| raw RMSE_SC        | recomputed reference          |                 -0.914 |  -0.963 |  -0.851 |    20 |     0 |
| raw RMSE_SC        | q = 0 reference (sensitivity) |                 -0.930 |  -0.967 |  -0.885 |    20 |     0 |
| effective rank     | recomputed reference          |                 -0.346 |  -0.637 |  -0.023 |    14 |     6 |
| effective rank     | q = 0 reference (sensitivity) |                 -0.326 |  -0.630 |   0.017 |    14 |     6 |
| d_spec_rel         | recomputed reference          |                  0.269 |  -0.086 |   0.586 |     8 |    12 |
| d_spec_rel         | q = 0 reference (sensitivity) |                  0.256 |  -0.109 |   0.581 |     8 |    12 |
| d_spec_norm        | recomputed reference          |                  0.377 |   0.043 |   0.663 |     6 |    14 |
| d_spec_norm        | q = 0 reference (sensitivity) |                  0.353 |   0.018 |   0.647 |     7 |    13 |

Paired: rho(normalised RMSE_SC, target) - rho(SVD RMSE, target) = +0.397 [+0.066, +0.766]

Other metrics and cutoffs, normalised RMSE_SC (recomputed reference):
  precision@10: -0.420 [-0.725, -0.073]
  recall@10: -0.457 [-0.757, -0.103]
  ndcg@10: -0.434 [-0.734, -0.086]
  mrr@10: -0.431 [-0.731, -0.083]
  precision@20: -0.434 [-0.734, -0.085]
  recall@20: -0.446 [-0.746, -0.094]
  ndcg@20: -0.443 [-0.743, -0.091]
  mrr@20: -0.426 [-0.731, -0.071]

LightGCN (q in {0, 0.5, 1}, 20 datasets): 
  rho(sc_rmse_norm, target) mean -0.450 [-0.725, -0.150]
  rho(d_spec, target) mean +0.800 [+0.625, +0.925]
  rho(svd_rmse, target) mean -0.600 [-0.775, -0.400]
  target vs q: -0.700 [-0.900, -0.449]

Target per dataset and q (EASE, recomputed reference):

| dataset                         |    0.0 |    0.1 |   0.25 |    0.5 |   0.75 |    1.0 |
|:--------------------------------|-------:|-------:|-------:|-------:|-------:|-------:|
| Amazon_Books                    |  1.88  |  1.714 |  1.401 |  0.554 | -0.678 | -1.066 |
| Amazon_Grocery_and_Gourmet_Food |  0.941 |  0.809 |  0.506 | -0.145 | -0.545 | -0.68  |
| Amazon_Movies_and_TV            |  0.876 |  0.73  |  0.5   | -0.13  | -0.886 | -0.874 |
| BeerAdvocate                    |  0.555 |  0.441 |  0.247 |  0.007 | -0.193 | -0.082 |
| Behance                         |  0.934 |  0.795 |  0.44  | -0.305 | -0.731 | -0.708 |
| DianPing                        |  3.878 |  3.701 |  3.387 |  2.563 |  0.19  | -1.195 |
| Food                            |  0.055 | -0.021 | -0.169 | -0.323 | -0.389 | -0.424 |
| GoodReads                       |  1.141 |  0.933 |  0.652 |  0.187 | -0.178 | -0.315 |
| RateBeer                        |  0.624 |  0.487 |  0.303 |  0.025 | -0.23  | -0.301 |
| RentTheRunway                   |  0.809 |  0.735 |  0.486 | -0.128 | -0.404 | -0.536 |
| Twitch-100k                     |  1.299 |  1.082 |  0.865 |  0.039 | -1.001 | -0.998 |
| anime                           |  1.189 |  0.914 |  0.5   | -0.094 | -0.505 | -0.582 |
| book-crossing                   |  1.376 |  1.187 |  0.838 | -0.061 | -0.666 | -0.656 |
| lastfm                          |  1.25  |  1.132 |  0.88  |  0.325 | -0.186 | -0.317 |
| ml-1m                           |  0.265 |  0.063 | -0.1   | -0.188 | -0.056 | -0.047 |
| netflix                         |  0.647 |  0.443 |  0.215 | -0.075 | -0.299 | -0.383 |
| pinterest                       |  2.438 |  2.362 |  2.207 |  1.767 |  0.171 | -0.506 |
| steam                           | -0.025 | -0.02  | -0.039 | -0.046 | -0.063 | -0.093 |
| yahoo-music                     |  1.231 |  1.048 |  0.798 |  0.286 | -0.188 | -0.286 |
| yelp2022                        |  1.612 |  1.489 |  1.281 |  0.63  | -0.592 | -0.697 |
