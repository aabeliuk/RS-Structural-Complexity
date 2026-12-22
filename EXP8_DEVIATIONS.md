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

## 2026-12-22 15:10 -03: Phase 2 cross-check within the same tolerance; cost
- The relocation-on readouts of the 10 added datasets reproduce results/exp4/readouts_phase2 (same code, same seed) to
  at most 5.5e-05 per draw (retailrocket-view, R1mic), the same SVD floating-point noise as in Step 1; the values of
  this run are used.
- The 20-main correlation tables (stability_psweep_correlations.md, readouts_phase1.csv target columns) are reproduced
  from the stored values to their rounding (max 5.0e-03 on values stored with 2-3 decimals).
- No undefined value occurred (no draw with zero recovery for any measure or reference); the handling rule of the
  design was not needed.
- Wall-clock: Step 1 reproduction 3 min (4 processes); Step 2 2026-12-22 12:59 to 15:02 (2 h 03 min, 4 processes,
  machine load 16-18 from other users' jobs); sums of per-job times: p-sweep 5.11 h, readouts 2.93 h.
