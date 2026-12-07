"""
Experiment 2 (EXP2_DESIGN.md), Part A scores and noise injection; also the clean-data scores for Part B.

Data: the 20 main-study datasets, seed-0 instance (<dataset>__b400k_s0); train/valid/test unchanged;
only the training file is manipulated.

Noise injection (inject): per user, round(r * n_u) training interactions chosen uniformly are replaced
by items the user has not interacted with in train, validation or test, drawn with probability
proportional to training popularity (mode 'pop') or uniformly over the training catalog (mode
'uniform'); the replaced row keeps its timestamp; each user keeps the same number of training rows.
Seed fixed (0). The labels are returned separately and never passed to a score function.

Scores (all oriented HIGHER = more likely noise / harder), computed from (user_id, item_id, timestamp)
only, binary:
  SC            perturbation error of compute_difficult_ratings (run_experiments.py) in binary mode,
                same per-partition procedure on the given training file: 10 partitions (p = 0.1), state
                reset per partition, alpha = 0 (relocation of the partition's entries to random empty
                cells), k = min(50, min(n, m) / 4), svds of the perturbed matrix, corrected singular
                values (compute_perturbation_impact), squared error of the removed entry; mean over 3
                repetitions with np.random seeded 0, 1, 2.
  SVD-heldout   same partitions, same svds of the perturbed matrix, prediction with the uncorrected
                singular values; same repetitions.
  SVD-insample  squared residual of the rank-k SVD of the full training matrix (selection_baselines).
  Sim, popularity, BPR loss, CE loss: selection_baselines.py, sign flipped (higher = noise).
  Random        uniform, seed 0.

Usage: python exp2_scores.py run [--procs 3] [--datasets ...] | pilot <dataset>
Output: results/exp2/scores/<dataset>__<condition>.pkl (scores, labels, timings), results/exp2/injected/
"""
import argparse
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import run_experiments as rx               # noqa: F401  (puts RS_Benchmark/structural_perturbation on the path)
import selection_baselines as SB
from structural_perturbation import compute_perturbation_impact, convert_to_sparse_matrix, sample_zero_forever

import exp1_study as S

OUT = 'results/exp2/'
DATASETS = ['Amazon_Books', 'Amazon_Grocery_and_Gourmet_Food', 'Amazon_Movies_and_TV', 'BeerAdvocate', 'Behance',
            'DianPing', 'Food', 'GoodReads', 'RateBeer', 'RentTheRunway', 'Twitch-100k', 'anime', 'book-crossing',
            'lastfm', 'ml-1m', 'netflix', 'pinterest', 'steam', 'yahoo-music', 'yelp2022']
CONDITIONS = [('clean', 0.0, None), ('pop_r20', 0.2, 'pop'), ('pop_r10', 0.1, 'pop'), ('pop_r30', 0.3, 'pop'),
              ('uni_r20', 0.2, 'uniform')]
SCORES = ['SC', 'SVD_heldout', 'SVD_insample', 'Sim', 'popularity', 'BPR_loss', 'CE_loss', 'Random']
N_PARTITIONS, P_REPS, K_MAX = 10, [0, 1, 2], 50
SCORE_COLS = ['user_id', 'item_id', 'timestamp']      # the only columns a score function receives


def load(ds):
    sp = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))
    return sp['train'].reset_index(drop=True), sp['valid'], sp['test'], sp['items']


def inject(tr, va, te, r, mode, seed=0):
    rng = np.random.RandomState(seed)
    pop = tr.item_id.value_counts()
    cat, prob = pop.index.to_numpy(), (pop / pop.sum()).to_numpy()
    forbidden = pd.concat([tr, va, te]).groupby('user_id').item_id.agg(set)
    noisy = tr.copy()
    label = np.zeros(len(tr), bool)
    items = tr.item_id.to_numpy(dtype=object).copy()
    for u, rows in tr.groupby('user_id', sort=True).indices.items():
        m = int(round(r * len(rows)))
        if m == 0:
            continue
        pick = rng.choice(rows, m, replace=False)
        seen, new = set(forbidden[u]), []
        while len(new) < m:
            cand = rng.choice(cat, 4 * m, p=prob if mode == 'pop' else None)
            for c in cand:
                if c not in seen:
                    seen.add(c)
                    new.append(c)
                    if len(new) == m:
                        break
        items[pick] = new
        label[pick] = True
    noisy['item_id'] = items
    return noisy, pd.Series(label, index=noisy.index, name='injected')


def sc_and_svd_heldout(df):
    """SC and SVD-heldout for every row of df (binary), mean over the repetitions."""
    df = df.assign(rating=1.0)
    M, umap, imap = convert_to_sparse_matrix(df)
    M = M.astype('float32')
    k = min(K_MAX, int(min(M.shape) / 4))
    rows, cols = umap[df.user_id].to_numpy(), imap[df.item_id].to_numpy()
    sc = np.zeros(len(df))
    ho = np.zeros(len(df))
    for rep in P_REPS:
        np.random.seed(rep)
        parts = np.array_split(np.random.permutation(len(df)), N_PARTITIONS)
        for part in parts:
            M_P = M.tolil()                                # state reset: start from the unperturbed matrix
            zero_cells = sample_zero_forever(M)
            for j in part:                                 # alpha = 0: relocate every entry of the partition
                nr, nc = next(zero_cells)
                M_P[nr, nc] = M[rows[j], cols[j]]
                M_P[rows[j], cols[j]] = 0
            M_P = M_P.tocsr()
            M_P.eliminate_zeros()
            (U, s_tilde, Vt), Sigma, _ = compute_perturbation_impact(M, M_P, k)
            s = Sigma.diagonal()
            Ur, Vc = U[rows[part]], Vt[:, cols[part]].T
            true = 1.0
            sc[part] += (true - np.einsum('ij,j,ij->i', Ur, s_tilde, Vc)) ** 2
            ho[part] += (true - np.einsum('ij,j,ij->i', Ur, s, Vc)) ** 2
    return pd.Series(sc / len(P_REPS), index=df.index), pd.Series(ho / len(P_REPS), index=df.index)


def all_scores(df, log):
    """df: (user_id, item_id, timestamp) only. Returns {score: Series (higher = noise)}, {score: seconds}."""
    assert list(df.columns) in (SCORE_COLS, SCORE_COLS[:2]), df.columns
    log['columns_seen'] = list(df.columns)
    out, sec = {}, {}
    t = time.time()
    out['SC'], out['SVD_heldout'] = sc_and_svd_heldout(df)
    sec['SC+SVD_heldout'] = time.time() - t
    d = df.assign(rating=1.0)
    for name, f in [('SVD_insample', lambda: -SB.svd_residual_scores(d)), ('Sim', lambda: -SB.item_similarity_scores(d)),
                    ('popularity', lambda: -SB.popularity_scores(d)), ('BPR_loss', lambda: -SB.loss_pruning_scores(d)),
                    ('CE_loss', lambda: -SB.tce_selection_scores(d)),
                    ('Random', lambda: pd.Series(np.random.RandomState(0).rand(len(d)), index=d.index))]:
        t = time.time()
        out[name] = f().astype(float)
        sec[name] = time.time() - t
    return out, sec


def job(args):
    ds, cond, r, mode = args
    path = OUT + f'scores/{ds}__{cond}.pkl'
    if os.path.exists(path):
        return path
    t0 = time.time()
    tr, va, te, items = load(ds)
    if cond == 'clean':
        noisy, label = tr, pd.Series(False, index=tr.index, name='injected')
    else:
        noisy, label = inject(tr, va, te, r, mode)
    checks = dict(users_unchanged=bool(noisy.groupby('user_id').size().equals(tr.groupby('user_id').size())),
                  rows_unchanged=len(noisy) == len(tr),
                  no_duplicate_pairs=not noisy.duplicated(['user_id', 'item_id']).any(),
                  injected_not_in_valid_test=not noisy[label.values].merge(pd.concat([va, te])[['user_id', 'item_id']],
                                                                           on=['user_id', 'item_id']).shape[0],
                  injected_share=float(label.mean()))
    log = {}
    scores, sec = all_scores(noisy[[c for c in SCORE_COLS if c in noisy.columns]].copy(), log)
    checks['score_columns_seen'] = log['columns_seen']
    checks['labels_seen_by_scores'] = 'injected' in log['columns_seen']
    os.makedirs(OUT + 'injected', exist_ok=True)
    if cond != 'clean':
        noisy.assign(injected=label.values).to_pickle(OUT + f'injected/{ds}__{cond}.pkl')
    res = dict(dataset=ds, condition=cond, r=r, mode=mode, scores=pd.DataFrame(scores), label=label, seconds=sec,
               checks=checks, total_seconds=time.time() - t0, n=len(noisy))
    pickle.dump(res, open(path, 'wb'))
    print(f"{ds} {cond}: {time.time() - t0:.0f}s {sec} {checks}", flush=True)
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'pilot'])
    ap.add_argument('datasets', nargs='*')
    ap.add_argument('--procs', type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT + 'scores', exist_ok=True)
    names = a.datasets or DATASETS
    if a.cmd == 'pilot':
        job((names[0], 'pop_r20', 0.2, 'pop'))
        sys.exit()
    jobs = [(ds, c, r, m) for c, r, m in CONDITIONS for ds in names]     # primary condition first
    jobs = sorted(jobs, key=lambda j: [c for c, _, _ in CONDITIONS].index(j[1]) if j[1] != 'clean' else 9)
    with Pool(a.procs) as p:
        p.map(job, jobs, chunksize=1)
