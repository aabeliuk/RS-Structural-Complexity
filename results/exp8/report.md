# Experiment 8 (exploratory): p-sweep and alternative ranking readouts on 30 datasets

Design: EXP8_DESIGN.md (acf98c4). Target: log(best / most-popular NDCG@10), best = validation-selected of 15 (dataset_table_followup.csv). Spearman [bootstrap 95% CI over datasets, 2,000 resamples, seed 0, the same resamples for every score within a set]; * = CI excludes 0.

## Checks

| check                                                                                    |   numbers |   max_abs_diff | at                              |
|:-----------------------------------------------------------------------------------------|----------:|---------------:|:--------------------------------|
| stability lastfm vs results/exp4/stability                                               |      5120 |        3.4e-05 | /p/0.5[0]/plain                 |
| readouts lastfm vs results/exp4/readouts                                                 |       274 |        7.8e-07 | /reloc_off/draws[6]/plain/R2    |
| stability ml-1m vs results/exp4/stability                                                |      6258 |        7.5e-05 | /c200[3][197]                   |
| readouts ml-1m vs results/exp4/readouts                                                  |       274 |        1.5e-04 | /reloc_on/draws[6]/corrected/R1 |
| readouts gowalla relocation on vs results/exp4/readouts_phase2                           |       152 |        1.3e-06 | /draws[4]/plain/R4              |
| readouts foursquare_TKY relocation on vs results/exp4/readouts_phase2                    |       152 |        5.9e-07 | /draws[9]/corrected/R4          |
| readouts tmall-buy relocation on vs results/exp4/readouts_phase2                         |       152 |        1.2e-06 | /draws[7]/corrected/R2          |
| readouts retailrocket-view relocation on vs results/exp4/readouts_phase2                 |       152 |        5.5e-05 | /draws[8]/plain/R1mic           |
| readouts ta-feng relocation on vs results/exp4/readouts_phase2                           |       152 |        3.1e-05 | /draws[7]/corrected/R1mic       |
| readouts mind relocation on vs results/exp4/readouts_phase2                              |       152 |        1.3e-06 | /draws[3]/plain/R2              |
| readouts Amazon_Electronics relocation on vs results/exp4/readouts_phase2                |       152 |        4.2e-06 | /draws[7]/corrected/R2          |
| readouts KGRec-music relocation on vs results/exp4/readouts_phase2                       |       152 |        3.1e-05 | /draws[1]/corrected/R1mic       |
| readouts Amazon_Clothing_Shoes_and_Jewelry relocation on vs results/exp4/readouts_phase2 |       152 |        1.3e-06 | /draws[4]/plain/R2              |
| readouts Alibaba-iFashion relocation on vs results/exp4/readouts_phase2                  |       152 |        2.7e-07 | /draws[9]/plain/R4              |

stability_psweep.csv (20 main) rebuilt from the stored JSON: 200 rows, max |diff| 4.4e-16.
stability_psweep_correlations.md recomputed: 30 cells (rho, lo, hi), max |diff| 5.0e-03 (stored values have 3 / 2 decimals).
readouts_phase1_values.csv (20 main, corrected) rebuilt from the stored JSON: max |diff| 4.4e-16.
readouts_phase1.csv target columns recomputed: 36 cells, max |diff| 5.0e-03 (stored with 2 decimals).

## Table 1. Perturbation size: Spearman of log(recall / popularity recall) with the gain

|   k |    p | 20 main: uncorrected   | 20 main: corrected     | 20 main: correction only   | 10 added: uncorrected   | 10 added: corrected    | 10 added: correction only   | 30: uncorrected        | 30: corrected          | 30: correction only    |
|----:|-----:|:-----------------------|:-----------------------|:---------------------------|:------------------------|:-----------------------|:----------------------------|:-----------------------|:-----------------------|:-----------------------|
|  50 | 0.05 | +0.701 [+0.26, +0.91]* | +0.701 [+0.26, +0.91]* | +0.767 [+0.36, +0.95]*     | +0.782 [+0.32, +1.00]*  | +0.782 [+0.32, +1.00]* | +0.794 [+0.35, +0.99]*      | +0.854 [+0.68, +0.94]* | +0.854 [+0.68, +0.94]* | +0.829 [+0.64, +0.93]* |
|  50 | 0.1  | +0.789 [+0.41, +0.95]* | +0.795 [+0.42, +0.95]* | +0.808 [+0.46, +0.96]*     | +0.806 [+0.35, +1.00]*  | +0.806 [+0.35, +1.00]* | +0.867 [+0.44, +1.00]*      | +0.886 [+0.73, +0.95]* | +0.895 [+0.76, +0.95]* | +0.850 [+0.68, +0.93]* |
|  50 | 0.2  | +0.780 [+0.39, +0.94]* | +0.783 [+0.40, +0.94]* | +0.800 [+0.45, +0.95]*     | +0.794 [+0.37, +1.00]*  | +0.794 [+0.37, +1.00]* | +0.879 [+0.44, +1.00]*      | +0.891 [+0.75, +0.95]* | +0.893 [+0.76, +0.95]* | +0.820 [+0.62, +0.93]* |
|  50 | 0.3  | +0.779 [+0.39, +0.94]* | +0.794 [+0.42, +0.95]* | +0.820 [+0.48, +0.97]*     | +0.782 [+0.32, +0.99]*  | +0.794 [+0.37, +1.00]* | +0.806 [+0.35, +1.00]*      | +0.880 [+0.75, +0.94]* | +0.876 [+0.73, +0.94]* | +0.827 [+0.63, +0.94]* |
|  50 | 0.5  | +0.776 [+0.40, +0.93]* | +0.788 [+0.43, +0.94]* | +0.798 [+0.45, +0.96]*     | +0.782 [+0.32, +0.99]*  | +0.782 [+0.32, +0.99]* | +0.758 [+0.21, +0.99]*      | +0.825 [+0.63, +0.92]* | +0.828 [+0.62, +0.93]* | +0.769 [+0.51, +0.92]* |
| 200 | 0.05 | +0.820 [+0.49, +0.95]* | +0.815 [+0.48, +0.94]* | +0.761 [+0.35, +0.94]*     | +0.697 [+0.16, +0.96]*  | +0.697 [+0.16, +0.96]* | +0.891 [+0.47, +1.00]*      | +0.871 [+0.73, +0.93]* | +0.878 [+0.74, +0.94]* | +0.848 [+0.66, +0.94]* |
| 200 | 0.1  | +0.832 [+0.52, +0.94]* | +0.794 [+0.45, +0.94]* | +0.762 [+0.37, +0.94]*     | +0.721 [+0.19, +0.99]*  | +0.721 [+0.19, +0.99]* | +0.806 [+0.35, +1.00]*      | +0.881 [+0.75, +0.94]* | +0.878 [+0.74, +0.94]* | +0.830 [+0.64, +0.93]* |
| 200 | 0.2  | +0.818 [+0.50, +0.93]* | +0.741 [+0.37, +0.93]* | +0.788 [+0.43, +0.94]*     | +0.721 [+0.19, +0.99]*  | +0.745 [+0.22, +1.00]* | +0.806 [+0.35, +1.00]*      | +0.873 [+0.74, +0.93]* | +0.874 [+0.72, +0.94]* | +0.814 [+0.61, +0.92]* |
| 200 | 0.3  | +0.802 [+0.48, +0.93]* | +0.759 [+0.37, +0.94]* | +0.786 [+0.43, +0.94]*     | +0.721 [+0.21, +0.99]*  | +0.721 [+0.21, +0.99]* | +0.806 [+0.36, +1.00]*      | +0.876 [+0.75, +0.93]* | +0.874 [+0.73, +0.94]* | +0.788 [+0.55, +0.92]* |
| 200 | 0.5  | +0.798 [+0.48, +0.93]* | +0.776 [+0.41, +0.94]* | +0.767 [+0.40, +0.94]*     | +0.697 [+0.17, +0.96]*  | +0.697 [+0.17, +0.96]* | +0.661 [-0.03, +0.96]       | +0.852 [+0.70, +0.92]* | +0.821 [+0.63, +0.93]* | +0.743 [+0.46, +0.91]* |

Non-finite sweep scores: none.

## Table 2. Mean c_j over the 5 leading directions (k = 200), against 1 / (1 - p)

|      p |   1/(1-p) |   20 main: mean |   20 main: min |   20 main: max |   10 added: mean |   10 added: min |   10 added: max |   30: mean |   30: min |   30: max | 30: datasets above 1/(1-p)   |
|-------:|----------:|----------------:|---------------:|---------------:|-----------------:|----------------:|----------------:|-----------:|----------:|----------:|:-----------------------------|
| 0.0500 |    1.0526 |          1.0355 |         1.0123 |         1.0494 |           1.0283 |          1.0058 |          1.0449 |     1.0331 |    1.0058 |    1.0494 | 0/30                         |
| 0.1000 |    1.1111 |          1.0737 |         1.0283 |         1.1028 |           1.0586 |          1.0125 |          1.0926 |     1.0686 |    1.0125 |    1.1028 | 0/30                         |
| 0.2000 |    1.2500 |          1.1594 |         1.0571 |         1.2293 |           1.1231 |          1.0275 |          1.2043 |     1.1473 |    1.0275 |    1.2293 | 0/30                         |
| 0.3000 |    1.4286 |          1.2588 |         1.0864 |         1.3835 |           1.1937 |          1.0463 |          1.3355 |     1.2371 |    1.0463 |    1.3835 | 0/30                         |
| 0.5000 |    2.0000 |          1.4993 |         1.1515 |         1.8344 |           1.3730 |          1.0873 |          1.6849 |     1.4572 |    1.0873 |    1.8344 | 0/30                         |

## Table 3. Alternative ranking measures (k = 50, p = 0.1, 10 draws): Spearman with the gain

Relocation on (the paper's setting):

| measure                           | form                    | reconstruction   | 20 main                | 10 added               | 30                     |
|:----------------------------------|:------------------------|:-----------------|:-----------------------|:-----------------------|:-----------------------|
| pooled recovery (R1mic)           | raw                     | corrected        | -0.235 [-0.69, +0.28]  | +0.515 [-0.24, +0.96]  | +0.068 [-0.35, +0.48]  |
| pooled recovery (R1mic)           | raw                     | uncorrected      | -0.215 [-0.70, +0.30]  | +0.515 [-0.24, +0.96]  | +0.075 [-0.35, +0.49]  |
| pooled recovery (R1mic)           | log ratio to popularity | corrected        | +0.795 [+0.42, +0.95]* | +0.806 [+0.36, +1.00]* | +0.890 [+0.74, +0.95]* |
| pooled recovery (R1mic)           | log ratio to popularity | uncorrected      | +0.786 [+0.40, +0.95]* | +0.806 [+0.36, +1.00]* | +0.885 [+0.73, +0.95]* |
| recovery averaged over users (R1) | raw                     | corrected        | -0.159 [-0.65, +0.35]  | +0.430 [-0.42, +0.96]  | +0.067 [-0.36, +0.48]  |
| recovery averaged over users (R1) | raw                     | uncorrected      | -0.159 [-0.65, +0.35]  | +0.430 [-0.42, +0.96]  | +0.067 [-0.36, +0.48]  |
| recovery averaged over users (R1) | log ratio to popularity | corrected        | +0.600 [+0.12, +0.90]* | +0.879 [+0.47, +1.00]* | +0.821 [+0.59, +0.94]* |
| recovery averaged over users (R1) | log ratio to popularity | uncorrected      | +0.595 [+0.12, +0.89]* | +0.879 [+0.47, +1.00]* | +0.820 [+0.59, +0.93]* |
| AUC hidden vs never-observed (R2) | raw                     | corrected        | +0.096 [-0.40, +0.57]  | +0.782 [+0.16, +1.00]* | +0.392 [-0.01, +0.71]  |
| AUC hidden vs never-observed (R2) | raw                     | uncorrected      | +0.180 [-0.33, +0.63]  | +0.745 [+0.08, +0.99]* | +0.446 [+0.04, +0.74]* |
| AUC hidden vs never-observed (R2) | log ratio to popularity | corrected        | +0.598 [+0.16, +0.87]* | +0.600 [-0.02, +0.87]  | +0.754 [+0.54, +0.88]* |
| AUC hidden vs never-observed (R2) | log ratio to popularity | uncorrected      | +0.630 [+0.18, +0.88]* | +0.588 [-0.06, +0.83]  | +0.758 [+0.54, +0.88]* |
| global top-L precision (R3)       | raw                     | corrected        | -0.134 [-0.64, +0.37]  | +0.467 [-0.35, +0.95]  | +0.131 [-0.29, +0.50]  |
| global top-L precision (R3)       | raw                     | uncorrected      | -0.134 [-0.64, +0.37]  | +0.467 [-0.35, +0.95]  | +0.135 [-0.29, +0.51]  |
| global top-L precision (R3)       | log ratio to popularity | corrected        | +0.586 [+0.13, +0.88]* | +0.830 [+0.36, +1.00]* | +0.787 [+0.54, +0.92]* |
| global top-L precision (R3)       | log ratio to popularity | uncorrected      | +0.586 [+0.13, +0.88]* | +0.830 [+0.36, +1.00]* | +0.787 [+0.54, +0.92]* |
| AUC hidden vs relocated (R4)      | raw                     | corrected        | -0.051 [-0.50, +0.41]  | +0.636 [-0.14, +1.00]  | +0.236 [-0.15, +0.57]  |
| AUC hidden vs relocated (R4)      | raw                     | uncorrected      | -0.054 [-0.52, +0.42]  | +0.636 [-0.14, +1.00]  | +0.235 [-0.16, +0.57]  |
| AUC hidden vs relocated (R4)      | log ratio to popularity | corrected        | +0.359 [-0.13, +0.74]  | +0.842 [+0.38, +0.99]* | +0.533 [+0.18, +0.77]* |
| AUC hidden vs relocated (R4)      | log ratio to popularity | uncorrected      | +0.424 [-0.08, +0.79]  | +0.806 [+0.36, +0.97]* | +0.565 [+0.20, +0.79]* |

Relocation off:

| measure                           | form                    | reconstruction   | 20 main                | 10 added               | 30                     |
|:----------------------------------|:------------------------|:-----------------|:-----------------------|:-----------------------|:-----------------------|
| pooled recovery (R1mic)           | raw                     | corrected        | -0.235 [-0.69, +0.28]  | +0.515 [-0.24, +0.96]  | +0.077 [-0.34, +0.49]  |
| pooled recovery (R1mic)           | raw                     | uncorrected      | -0.239 [-0.70, +0.28]  | +0.467 [-0.37, +0.96]  | +0.067 [-0.35, +0.48]  |
| pooled recovery (R1mic)           | log ratio to popularity | corrected        | +0.786 [+0.41, +0.95]* | +0.806 [+0.36, +1.00]* | +0.889 [+0.73, +0.95]* |
| pooled recovery (R1mic)           | log ratio to popularity | uncorrected      | +0.782 [+0.39, +0.95]* | +0.806 [+0.36, +1.00]* | +0.886 [+0.73, +0.95]* |
| recovery averaged over users (R1) | raw                     | corrected        | -0.135 [-0.63, +0.40]  | +0.430 [-0.42, +0.96]  | +0.078 [-0.35, +0.49]  |
| recovery averaged over users (R1) | raw                     | uncorrected      | -0.135 [-0.63, +0.40]  | +0.430 [-0.42, +0.96]  | +0.078 [-0.35, +0.49]  |
| recovery averaged over users (R1) | log ratio to popularity | corrected        | +0.577 [+0.09, +0.89]* | +0.891 [+0.49, +1.00]* | +0.820 [+0.58, +0.94]* |
| recovery averaged over users (R1) | log ratio to popularity | uncorrected      | +0.577 [+0.09, +0.89]* | +0.891 [+0.49, +1.00]* | +0.820 [+0.58, +0.94]* |
| AUC hidden vs never-observed (R2) | raw                     | corrected        | +0.135 [-0.36, +0.58]  | +0.782 [+0.16, +1.00]* | +0.406 [-0.01, +0.72]  |
| AUC hidden vs never-observed (R2) | raw                     | uncorrected      | +0.226 [-0.29, +0.65]  | +0.745 [+0.08, +0.99]* | +0.462 [+0.06, +0.75]* |
| AUC hidden vs never-observed (R2) | log ratio to popularity | corrected        | +0.621 [+0.18, +0.88]* | +0.600 [-0.02, +0.87]  | +0.762 [+0.54, +0.88]* |
| AUC hidden vs never-observed (R2) | log ratio to popularity | uncorrected      | +0.675 [+0.25, +0.91]* | +0.600 [-0.02, +0.87]  | +0.774 [+0.56, +0.89]* |
| global top-L precision (R3)       | raw                     | corrected        | -0.134 [-0.64, +0.37]  | +0.467 [-0.35, +0.95]  | +0.131 [-0.29, +0.50]  |
| global top-L precision (R3)       | raw                     | uncorrected      | -0.134 [-0.64, +0.37]  | +0.467 [-0.35, +0.95]  | +0.131 [-0.29, +0.50]  |
| global top-L precision (R3)       | log ratio to popularity | corrected        | +0.574 [+0.12, +0.87]* | +0.830 [+0.36, +1.00]* | +0.789 [+0.55, +0.92]* |
| global top-L precision (R3)       | log ratio to popularity | uncorrected      | +0.574 [+0.12, +0.87]* | +0.830 [+0.36, +1.00]* | +0.789 [+0.55, +0.92]* |

Undefined values (a draw with zero for a measure or for its popularity reference):

none

Combined files: results/exp8/stability_psweep_30.csv, results/exp8/readouts_values_30.csv.
