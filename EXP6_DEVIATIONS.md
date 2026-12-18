# Experiment 6 extension: deviations (EXP6_DESIGN.md 556e988, amendments 1-2)

## 2026-12-16 20:10 -03: EASE on CPU, segmentation faults with 2 BLAS threads (infrastructure)
What: 16 EASE runs on the two largest catalogs (gowalla, 36,810 items; Alibaba-iFashion, 40,682 items) exited with
signal 11 within 35-220 s (results/exp6/ext30/failures.log; failed records kept in results/exp6/ext30/failed_runs/).
All 16 ran on the second CPU worker, started with OMP/MKL_NUM_THREADS = 2. A rerun of gowalla B_Random_s0_q50 with
faulthandler and 2 threads crashed in numpy.linalg.inv (OpenBLAS) called by RecBole's EASE.__init__; the same run
with 4 threads passed that point; four other runs on these two datasets with 4 threads (first CPU worker) had
already succeeded (gowalla B_SC_low_q50, A_noisy, A_Random_s1; Alibaba-iFashion B_Random_s2_q50).
Change: the second CPU worker runs with 4 threads, like the first. The 16 runs are re-run unchanged (same condition,
same code, same settings). Nothing else changes; no result had been looked at for these runs. Thread count changes
only the order of floating-point operations in the inverse.
Delay: about 4 hours on H5' and H6', which need these runs.

## 2026-12-18 09:35 -03: one EASE run killed (signal 9), most likely out of memory (infrastructure)
What: Alibaba-iFashion B_CE_low_q70 (EASE, CPU) was killed with signal 9 after 2,554 s (2026-12-17 12:30). At that
time three processes on the largest catalog (40,682 items) ran at once: this run (about 40 GB), Alibaba-iFashion
B_pop_tail_q70 on the other CPU worker (about 40 GB) and the Step 3 long-tail evaluation of Alibaba-iFashion on the
CPU (about 45 GB), above the 125 GB of the machine. The kernel log is not readable by this account, so the out-of-
memory kill is inferred from the memory use, not confirmed.
Change: the run is re-run unchanged on the remaining CPU worker (the second CPU worker had finished its queue); no
other CPU EASE run is started alongside the long-tail CPU evaluation. Failed record kept in failed_runs/.
