"""
Experiment 2, one-time equivalence check (EXP2_DESIGN.md implementation note, 2026-12-07).
On the ml-1m seed-0 training matrix, run the original compute_difficult_ratings (run_experiments.py)
and exp2_scores.sc_and_svd_heldout with the same matrix and the same seeds, one repetition at a
time (np.random seeded 0, 1, 2), binary, alpha = 0, 10 partitions, k = 50 capped, and report the
maximum absolute difference in the SC scores.
compute_difficult_ratings is run on the given matrix by replacing its hold-out step with an identity
(train = the given matrix, empty validation/test) and its cache path with a scratch file; nothing
else in the function is changed.
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

import run_experiments as rx
import exp2_scores as X

ds = sys.argv[1] if len(sys.argv) > 1 else 'ml-1m'
tr, va, te, items = X.load(ds)
df = tr[['user_id', 'item_id', 'timestamp']].assign(rating=1.0)
tmp = tempfile.mkdtemp()
rx.holdout_split = lambda d, mode, seed=None: (d, d.iloc[:0], d.iloc[:0])
rx.difficult_cache_path = lambda name: os.path.join(tmp, 'cache.pkl')
rx.CONFIG.update(alpha=0.0, n_partitions=10, n_components=50)
rows = []
for rep in X.P_REPS:
    np.random.seed(rep)
    orig = rx.compute_difficult_ratings(df.copy(), ds, force_recompute=True, hold_out='temporal')
    o = pd.Series({k: v for u in orig['per_user_difficulty'].values() for k, v in u['squared_errors'].items()}).sort_index().astype(float)
    X.P_REPS_SAVE = X.P_REPS
    X.P_REPS = [rep]
    sc, ho = X.sc_and_svd_heldout(tr[X.SCORE_COLS].copy())
    X.P_REPS = X.P_REPS_SAVE
    d = (o - sc.sort_index()).abs()
    rows.append(dict(seed=rep, n=len(o), max_abs_diff=d.max(), mean_abs_diff=d.mean(), mean_sc=o.mean(),
                     spearman=o.rank().corr(sc.sort_index().rank())))
    print(rows[-1], flush=True)
r = pd.DataFrame(rows)
print(r.to_string(index=False))
print('MAX ABS DIFFERENCE OVER ALL SEEDS:', r.max_abs_diff.max())
r.to_csv('results/exp2/sc_equivalence_check.csv', index=False)
