READOUT STUDY, PHASE 2 (confirmatory for the named variant), 10 added datasets

| dataset                           |   log_best_mp_ndcg@10 |   variant_corrected |   variant_correction_off |   draw_sd_corrected |   stored_C6_gain |
|:----------------------------------|----------------------:|--------------------:|-------------------------:|--------------------:|-----------------:|
| gowalla                           |                1.6844 |              1.6109 |                   1.6021 |              0.0549 |           1.6499 |
| foursquare_TKY                    |                0.2197 |             -0.194  |                  -0.2172 |              0.0761 |          -0.1806 |
| tmall-buy                         |                0.1195 |             -0.4417 |                  -0.4489 |              0.0635 |          -0.4538 |
| retailrocket-view                 |                3.1445 |              1.1514 |                   1.1031 |              0.0645 |           1.1142 |
| ta-feng                           |                0.4035 |              0.2931 |                   0.2899 |              0.06   |           0.3219 |
| mind                              |                0.5141 |             -0.6736 |                  -0.6801 |              0.048  |          -0.6564 |
| Amazon_Electronics                |                0.071  |             -0.3573 |                  -0.3663 |              0.1159 |          -0.3623 |
| KGRec-music                       |                2.2931 |              1.6436 |                   1.6442 |              0.0208 |           1.6362 |
| Amazon_Clothing_Shoes_and_Jewelry |                0.0063 |             -1.2352 |                  -1.2446 |              0.1391 |          -1.1959 |
| Alibaba-iFashion                  |                2.1312 |              0.961  |                   0.9502 |              0.0834 |           1.0251 |

| score                                             |    rho |   ci_lo |   ci_hi |   p_one_sided |
|:--------------------------------------------------|-------:|--------:|--------:|--------------:|
| R1mic, relocation on, corrected, log ratio [TEST] | 0.8061 |  0.3585 |  1.0000 |        0.0024 |
| same, correction off                              | 0.8061 |  0.3585 |  1.0000 |        0.0024 |
| stored C6-gain (H10a)                             | 0.7818 |  0.3208 |  0.9877 |        0.0038 |
