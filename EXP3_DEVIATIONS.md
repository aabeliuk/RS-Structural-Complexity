# Experiment 3, deviations from EXP3_DESIGN.md

Each entry: time, what deviates, why.


## 2026-12-09 10:40 -03: the most-popular reference is not invariant under rewiring (forced)
What: the design states that, because per-user and per-item training counts are preserved, the
most-popular reference is identical to q = 0. The pilot shows it is not (yelp2022, q = 0.1: most-popular
test NDCG@10 0.00492 vs 0.00508 at q = 0). The global popularity ranking is identical (item counts
are preserved, asserted), but the reference skips each user's own training items, and rewiring
changes which items those are, so the per-user ranked lists change.
Why: a property of the reference, not of the rewiring. Found in the pilot, before any model fit.
Handling: the invariant asserted is the item popularity ranking (per-item counts); the most-popular
reference is recomputed and recorded for every rewired file, together with its q = 0 value.
Target definition for H9: pending the study owner's decision (proposed: log(best / most-popular)
with the reference recomputed for the same training file, i.e. the main-study definition applied
at each q; the q = 0 reference reported alongside as a sensitivity).

## 2026-12-09 12:30 -03: EASE computation on the GPU for catalogs up to 25,000 items (implementation)
RecBole's EASE computes on the CPU whatever the device (the earlier "GPU vs CPU" check of 2026-12-09
compared two CPU computations, hence its zero difference). ease_gpu.py computes the same quantities on
the GPU in float32 (G = X^T X + reg I, inverse via Cholesky, B = P / -diag(P), zero diagonal, scores
X[user] @ B) for catalogs of at most 25,000 items; larger catalogs keep RecBole's CPU path. Check on
GoodReads, B_SC_low_q50 (24,847 items): 37 stored metrics, max |GPU - CPU| = 4.0e-04 (valid_hit@10),
within 1e-3; test NDCG@10 0.209 in both; 37 s vs 166 s. Used for EASE runs started after this entry;
runs before it used the CPU path.
