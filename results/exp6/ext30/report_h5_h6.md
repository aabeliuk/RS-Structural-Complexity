H5 / H6 on 20, 10 and 30 (30 = pooled; bootstrap 2,000 resamples over datasets, seed 0)
| test   | set       |   n | mean [bootstrap 95% CI]       | positive   | leave-one-dataset-out mean range                                    |
|:-------|:----------|----:|:------------------------------|:-----------|:--------------------------------------------------------------------|
| H5     | 20 main   |  20 | +0.01076 [+0.00507, +0.01819] | 19/20      | [+0.00854 (without anime), +0.01145 (without steam)]                |
| H5     | 10 added  |  10 | +0.00883 [+0.00030, +0.02325] | 6/10       | [+0.00208 (without KGRec-music), +0.01016 (without tmall-buy)]      |
| H5     | 30 pooled |  30 | +0.01012 [+0.00455, +0.01660] | 25/30      | [+0.00807 (without KGRec-music), +0.01057 (without tmall-buy)]      |
| H6     | 20 main   |  20 | +0.26902 [+0.19375, +0.33878] | 18/20      | [+0.25538 (without netflix), +0.29023 (without steam)]              |
| H6     | 10 added  |  10 | +0.20135 [+0.10500, +0.32576] | 9/10       | [+0.15560 (without KGRec-music), +0.22471 (without foursquare_TKY)] |
| H6     | 30 pooled |  30 | +0.24647 [+0.18526, +0.30887] | 27/30      | [+0.23382 (without KGRec-music), +0.25958 (without steam)]          |

Note: RecBole stores NDCG@10 rounded to 4 decimals and no per-user values are stored, so the run values (e.g. ta-feng, three Random seeds all 0.0397 at 50%) are used as stored.
