H15 (EXP6_DESIGN amendment 1): long tail = test items outside the top 10% most popular (clean training counts); own EASE evaluation, 50% kept.

Rule (ii), full-data long-tail NDCG@10 > 0: 10/10 added pass; fail: none

H15 primary, 10 added datasets: long-tail RPA(SC_low) - RPA(pop_head) = +0.2573 [+0.1079, +0.4452] (9/10); exact sign-flip p = 0.002930; Holm with H14 (p = 0.000977): adjusted p H14 = 0.001953, H15 = 0.002930; H15 supported: True; H14 supported: True
H15 secondary (not in the Holm family), 10 added: absolute long-tail NDCG@10 SC_low - pop_head = +0.0058 [+0.0004, +0.0153] (9/10); exact sign-flip p = 0.022461

| dataset                           |    full |   SC_low |   pop_head | rule_ii   |   rpa_SC_low |   rpa_pop_head |   rpa_diff |   abs_diff |
|:----------------------------------|--------:|---------:|-----------:|:----------|-------------:|---------------:|-----------:|-----------:|
| gowalla                           | 0.03174 |  0.01153 |    0.01361 | True      |     -0.63659 |       -0.57114 |   -0.06545 |   -0.00208 |
| foursquare_TKY                    | 0.00342 |  0.00414 |    0.00094 | True      |      0.21188 |       -0.72517 |    0.93705 |    0.0032  |
| tmall-buy                         | 0.00985 |  0.00457 |    0.00277 | True      |     -0.53605 |       -0.71858 |    0.18253 |    0.0018  |
| retailrocket-view                 | 0.08247 |  0.04522 |    0.04102 | True      |     -0.45176 |       -0.50264 |    0.05088 |    0.0042  |
| ta-feng                           | 0.00971 |  0.00352 |    0.00153 | True      |     -0.63776 |       -0.84214 |    0.20438 |    0.00199 |
| mind                              | 0.00266 |  0.00132 |    0.00043 | True      |     -0.50501 |       -0.83963 |    0.33462 |    0.00089 |
| Amazon_Electronics                | 0.00098 |  0.00042 |    0.00034 | True      |     -0.57618 |       -0.64951 |    0.07333 |    7e-05   |
| KGRec-music                       | 0.09663 |  0.06413 |    0.01708 | True      |     -0.3363  |       -0.82321 |    0.48691 |    0.04705 |
| Amazon_Clothing_Shoes_and_Jewelry | 0.00066 |  0.00047 |    0.0003  | True      |     -0.28734 |       -0.54341 |    0.25607 |    0.00017 |
| Alibaba-iFashion                  | 0.0076  |  0.00327 |    0.00242 | True      |     -0.56925 |       -0.68225 |    0.113   |    0.00086 |
