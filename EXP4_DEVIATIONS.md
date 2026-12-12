# Experiment 4, deviations from EXP4_DESIGN.md

Each entry: time, what deviates, why.


## 2026-12-12: guard on the 10 added datasets removed for the exploratory rank sweep
What: the exploratory rank sweep (exp4_ksweep2.py; relocation on, 5 draws, seed 42; plain k in
{1, 2, 3, 5}; plain, corrected and correction only at k in {10, 50, 200}; flat U V' at k = 50 and 200;
full spectrum with 2 draws where it fits) is extended to the 10 added datasets. This removes the guard
that kept every Experiment 4 variant off those datasets.
Consequence: nothing computed on the 10 added datasets from here on is confirmatory. The two stored
confirmations are unaffected: H10a (C6-gain, Phase 2, f1a1c26 design / 759a09d results) and the
readout-study Phase 2 variant (R1mic, relocation on, corrected, log ratio; design f1a1c26, results e7ed6e8).
