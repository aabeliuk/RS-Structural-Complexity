# Experiment 5, deviations from EXP5_DESIGN.md

Each entry: time, what deviates, why.

## 2026-12-15: infinite metric values (H12, DianPing 100k samples)
What: on the three exp1_rerun 100k-interaction samples of DianPing, item popularity recovers none of the removed
interactions in 5 of the 15 draws, so log(R1mic / R1mic of popularity) is infinite in those draws and the dataset mean is +inf.
Handling: none needed for the pre-specified tests, which are rank-based and defined with infinite values: in the sign test
DianPing's difference metric(400k) - metric(100k) = -inf counts as not positive (against the prediction), and in the Spearman
of the two differences it is ranked last. The descriptive mean difference is undefined with DianPing; it is reported without
DianPing, together with both tests without DianPing as a sensitivity analysis. Found when the report was first run.
