"""
Experiment 3 (EXP3_DESIGN.md): degree-preserving rewiring of the training file, invariant checks and
predictors at each level q.

Rewiring (one seeded chain per dataset, seed 0): repeatedly pick two training interactions (u1,i1),
(u2,i2) uniformly at random and replace them with (u1,i2),(u2,i1) if u1 != u2, i1 != i2 and neither new
pair exists in the user's current training data or in the validation/test data. The file at level q is
the state when the share of training rows swapped at least once first reaches q; q = 1 is the state
after 10 x (number of training interactions) accepted swaps. Lower levels are prefixes of the same chain,
which is identical to separate runs with the same seed. Each row keeps its user and timestamp and gets
the new item.
Invariants asserted per file: per-user and per-item training counts unchanged; no duplicate pairs; no
training pair in validation/test; hence sparsity, n_users, n_items, interactions per user, Gini, entropy
identical; the most-popular reference (recomputed) identical to q = 0.
Predictors as in the main study (binary, p = 0.1, alpha = 0, k = 50 capped, 5 iterations, seed 42 inside
the library), with the between-iteration SDs the library returns, and d_spec_rel / d_spec_norm from the
recorded spectra (as in exp1_study_ksens.py).

  nice -n 19 python exp3_rewire.py run [procs] [datasets...]   |  python exp3_rewire.py report [datasets...]
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import exp1_rerun as E
import exp1_study as S

OUT = 'results/exp3/'
LEVELS = [0, 0.1, 0.25, 0.5, 0.75, 1]
DATASETS = ['Amazon_Books', 'Amazon_Grocery_and_Gourmet_Food', 'Amazon_Movies_and_TV', 'BeerAdvocate', 'Behance',
            'DianPing', 'Food', 'GoodReads', 'RateBeer', 'RentTheRunway', 'Twitch-100k', 'anime', 'book-crossing',
            'lastfm', 'ml-1m', 'netflix', 'pinterest', 'steam', 'yahoo-music', 'yelp2022']


def rewire(sp, seed=0):
    tr, va, te = sp['train'], sp['valid'], sp['test']
    users = pd.Index(pd.concat([tr.user_id, va.user_id, te.user_id]).unique())
    items = pd.Index(pd.concat([tr.item_id, va.item_id, te.item_id]).unique())
    nI = len(items)
    u = users.get_indexer(tr.user_id)
    it = items.get_indexer(tr.item_id).copy()
    key = lambda a, b: int(a) * nI + int(b)
    fixed = {key(a, b) for a, b in zip(users.get_indexer(pd.concat([va, te]).user_id),
                                       items.get_indexer(pd.concat([va, te]).item_id))}
    cur = {key(a, b) for a, b in zip(u, it)}
    n = len(u)
    rng = np.random.RandomState(seed)
    swapped = np.zeros(n, bool)
    n_sw, accepted, attempts = 0, 0, 0
    snaps = {0: it.copy()}
    targets = [q for q in LEVELS if 0 < q < 1]
    stats = {0: dict(accepted=0, attempts=0)}
    while True:
        a, b = rng.randint(0, n, size=2)
        attempts += 1
        u1, i1, u2, i2 = u[a], it[a], u[b], it[b]
        if u1 == u2 or i1 == i2:
            continue
        k1, k2 = key(u1, i2), key(u2, i1)
        if k1 in cur or k2 in cur or k1 in fixed or k2 in fixed:
            continue
        cur.discard(key(u1, i1)); cur.discard(key(u2, i2)); cur.add(k1); cur.add(k2)
        it[a], it[b] = i2, i1
        n_sw += (not swapped[a]) + (not swapped[b])
        swapped[a] = swapped[b] = True
        accepted += 1
        while targets and n_sw / n >= targets[0]:
            snaps[targets[0]] = it.copy()
            stats[targets[0]] = dict(accepted=accepted, attempts=attempts)
            targets.pop(0)
        if not targets and accepted >= 10 * n:
            snaps[1] = it.copy()
            stats[1] = dict(accepted=accepted, attempts=attempts, swapped_share=float(swapped.mean()))
            break
    return {q: tr.assign(item_id=items[snaps[q]].to_numpy()) for q in LEVELS}, stats


def check(tr0, trq, sp, items):
    from exp1_study import refs
    va, te = sp['valid'], sp['test']
    c = dict(users_counts_equal=tr0.groupby('user_id').size().sort_index().equals(trq.groupby('user_id').size().sort_index()),
             item_counts_equal=tr0.groupby('item_id').size().sort_index().equals(trq.groupby('item_id').size().sort_index()),
             no_duplicates=not trq.duplicated(['user_id', 'item_id']).any(),
             no_overlap_valid_test=trq.merge(pd.concat([va, te])[['user_id', 'item_id']], on=['user_id', 'item_id']).empty,
             same_rows_index=trq.index.equals(tr0.index),
             retained_share=float(len(tr0.merge(trq[['user_id', 'item_id']], on=['user_id', 'item_id'])) / len(tr0)))
    r0, rq = refs(tr0, va, te, items, 10), refs(trq, va, te, items, 10)
    c['mostpop_test_ndcg10_equal'] = r0['mostpop_test_ndcg@10'] == rq['mostpop_test_ndcg@10']
    c['mostpop_test_ndcg10'] = rq['mostpop_test_ndcg@10']           # reference for this training file
    c['mostpop_test_ndcg10_q0'] = r0['mostpop_test_ndcg@10']
    c['item_popularity_ranking_equal'] = tr0.item_id.value_counts().sort_index().equals(trq.item_id.value_counts().sort_index())
    return c


def predictors(tr):
    has_ts = 'timestamp' in tr.columns and tr.timestamp.notna().all()
    base = tr[['user_id', 'item_id'] + (['timestamp'] if has_ts else [])].copy()
    R, _, _ = E.exp1.convert_to_sparse_matrix(base.assign(rating=1.0))
    R = R.astype('float32')
    rec, orig = [], E.exp1.compute_perturbation_impact

    def recording(*a, **kw):
        out = orig(*a, **kw)
        rec.append((np.asarray(out[1].diagonal(), float), np.asarray(out[2].diagonal(), float)))
        return out
    E.exp1.compute_perturbation_impact = recording
    try:
        rmse, sd_rmse, d, sd_d, svd, sd_svd, _, _ = E.exp1.analytical_structural_perturbation_v2(
            base.assign(rating=1.0), p=0.1, n_iterations=5, n_components=50, alpha=0.0, time_sampling=False)
    finally:
        E.exp1.compute_perturbation_impact = orig
    per = lambda f: [f(s, st) for s, st in rec]
    rel = per(lambda s, st: np.mean(np.abs(st - s) / s))
    nrm = per(lambda s, st: np.mean(np.abs(st - s)) / np.mean(s))
    return dict(sc_rmse_norm=float(rmse / svd), d_spec=float(d), svd_rmse=float(svd), sc_rmse_raw=float(rmse),
                effective_rank=float(E.exp1.effective_rank(R, k=50)), d_spec_rel=float(np.mean(rel)),
                d_spec_norm=float(np.mean(nrm)), sd_sc_rmse_raw=float(sd_rmse), sd_d_spec=float(sd_d),
                sd_svd_rmse=float(sd_svd), sd_sc_rmse_norm_approx=float(sd_rmse / svd),
                sd_d_spec_rel=float(np.std(rel)), sd_d_spec_norm=float(np.std(nrm)))


def job(ds):
    path = OUT + f'{ds}.json'
    if os.path.exists(path):
        return
    os.makedirs(OUT + 'rewired', exist_ok=True)
    sp = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))
    t0 = time.time()
    files, stats = rewire(sp)
    t_rw = time.time() - t0
    res = dict(dataset=ds, n_train=len(sp['train']), rewire_seconds=t_rw, levels={})
    for q in LEVELS:
        trq = files[q]
        trq.to_pickle(OUT + f'rewired/{ds}__q{q}.pkl')
        c = check(sp['train'], trq, sp, sp['items'])
        assert all(c[k] for k in ['users_counts_equal', 'item_counts_equal', 'no_duplicates', 'no_overlap_valid_test',
                                  'same_rows_index']), (ds, q, c)   # most-popular: recorded, not asserted (EXP3_DEVIATIONS)
        t1 = time.time()
        p = predictors(trq)
        res['levels'][str(q)] = dict(**stats[q], **c, **p, predictor_seconds=time.time() - t1)
        print(ds, q, f"retained {c['retained_share']:.3f}", {k: round(v, 4) for k, v in p.items() if not k.startswith('sd_')},
              flush=True)
    json.dump(res, open(path, 'w'), indent=1)


def report(names):
    inst = pd.read_csv('results/exp1_study/instances.csv').set_index('instance')
    rows = []
    for ds in names:
        r = json.load(open(OUT + f'{ds}.json'))
        for q, v in r['levels'].items():
            rows.append(dict(dataset=ds, q=float(q), **{k: v[k] for k in ['retained_share', 'accepted', 'sc_rmse_norm', 'd_spec',
                                                                          'svd_rmse', 'sc_rmse_raw', 'effective_rank',
                                                                          'd_spec_rel', 'd_spec_norm']}))
        z = r['levels']['0']
        st = inst.loc[f'{ds}__b400k_s0']
        print(ds, 'q=0 reproduces the stored predictors:', abs(z['sc_rmse_norm'] - st.sc_rmse_norm_binary) < 1e-12,
              abs(z['d_spec'] - st.d_spec_binary) < 1e-12, '| rewiring', f"{r['rewire_seconds']:.0f}s")
    return pd.DataFrame(rows)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        procs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
        names = sys.argv[3:] or DATASETS
        with Pool(procs) as p:
            p.map(job, names, chunksize=1)
    else:
        print(report(sys.argv[2:] or DATASETS).round(4).to_markdown(index=False))
