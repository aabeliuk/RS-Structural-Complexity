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
