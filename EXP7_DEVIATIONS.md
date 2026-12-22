# Experiment 7, deviations from EXP7_DESIGN.md (05868de)

Each entry: time, what, why.

## 2026-12-22 01:05 -03: none affecting the protocol; notes
- Compute path: as declared in the design, every EASE fit used RecBole's CPU path with 4 BLAS threads (both GPUs were
  occupied by other users' jobs); the GPU path of Experiment 3 was not used. One worker ran the 5 catalogs above
  25,000 items one run at a time, a second worker the other 5. The 4-hour per-run limit (declared) was never reached:
  longest run 2,112 s (Alibaba-iFashion). No run failed (results/exp7/failures.log not created); no re-run.
- Alignment: SC_rank at q = 0 reproduces the stored value exactly on 9 datasets; on KGRec-music it differs by 4.7e-05
  (same draws of H; floating-point difference in the SVD under a different BLAS thread count, the same discrepancy seen
  in the in-sample readout of 2026-12-21). Normalised RMSE_SC and d_spec at q = 0 reproduce instances.csv (<= 2.2e-16);
  the q = 1 files are identical to the Phase 2 nulls and their predictors reproduce the Phase 2 values exactly.
- The rewiring and the measurements ran concurrently with the EASE workers and two exploratory jobs on the same machine
  (load 15-30 on 8 cores), so wall-clock times are inflated relative to an idle machine.
- Wall-clock: first rewired file 2026-12-21 12:21, last EASE run 2026-12-21 22:52 (about 10.5 h elapsed). Sums of
  per-run times: rewiring 0.19 h, predictors + rank readout 4.86 h, EASE 11.34 h.
