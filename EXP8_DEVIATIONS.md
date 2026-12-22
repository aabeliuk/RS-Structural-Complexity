# Experiment 8, deviations from EXP8_DESIGN.md (acf98c4)

Each entry: time, what, why.

## 2026-12-22 13:05 -03: reproduction tolerance about 1e-4, not 1e-6 (study owner's decision)
What: Step 1 re-ran exp4_stability and exp4_readouts unchanged on lastfm and ml-1m (results/exp8/repro/). Max |difference|
from the stored JSON over every stored number: stability lastfm 3.4e-05 (5,120 numbers), ml-1m 7.5e-05 (6,258);
readouts lastfm 7.8e-07 (274), ml-1m 1.5e-04 (274). The design asked for about 1e-6 or below and said a larger
difference stops the run.
Diagnosis: every popularity readout reproduces exactly (difference 0), so the perturbations (H, relocated cells, AUC
negatives) are identical; the differences come from the float32 ARPACK SVD (scipy svds), whose output depends on BLAS
threading (the stored runs' thread count was not recorded; this run used the default, 8 threads). Size: at most 1 of
32,215 hidden interactions changes rank class in one draw (ml-1m, relocation on); dataset-level log ratios differ by at
most 1.0e-4 (sweep) and 8.3e-05 (readouts); top-5 c_j by at most 1.1e-05; between-dataset SDs are of order 1.
Decision: the study owner chose to proceed (2026-12-22). The 10 added datasets are run with the same code and default
threading; the 20-main values are the stored ones, not recomputed.
