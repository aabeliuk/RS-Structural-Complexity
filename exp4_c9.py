"""
Experiment 4, fourth amendment (2026-12-09): C9, metrics with a degree-preserving perturbation.
20 main datasets, seed-0 training matrix; nothing on the 10 added datasets.

Same loop as analytical_structural_perturbation_v2 (binary, alpha = 0, p = 0.1, k = 50 capped at
min(n, m) / 4, 5 iterations, np.random.seed(42), same library calls in the same order), with the
perturbation step selectable:
  relocate  the library's: int(p * nnz) entries chosen with np.random.choice, each moved to a random empty
            cell (sample_zero_forever); errors on the original positions and the new positions.
  swap      the same int(p * nnz) entries (same np.random.choice draw), paired at random; a pair
            (u1,i1),(u2,i2) -> (u1,i2),(u2,i1) is rejected if u1 == u2, i1 == i2 or a new pair already
            exists in the current matrix; rejected entries are re-paired at random until at least 95%
            of the selected entries are swapped (or no further swap is possible). Row and column sums of
            M_P are asserted equal to those of M. Errors on the original positions of the swapped
            entries (removed set) and their new positions (added set), true values from M.
Then, as in the library: SVD of M_P and corrected singular values (compute_perturbation_impact),
predictions U diag(sigma_tilde) V^T, RMSE on the error set; d_spec = mean |sigma_tilde - sigma|;
SVD RMSE from a plain rank-k SVD of M on the same entries. d_spec_rel and d_spec_norm from the same
spectra.
  nice -n 19 python exp4_c9.py run [procs]  |  python exp4_c9.py check [dataset]
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.sparse.linalg import svds
from sklearn.metrics import mean_squared_error

import exp1_rerun as E
import exp1_study as S

SP = E.exp1
OUT = 'results/exp4/c9/'
DATASETS = ['Amazon_Books', 'Amazon_Grocery_and_Gourmet_Food', 'Amazon_Movies_and_TV', 'BeerAdvocate', 'Behance',
            'DianPing', 'Food', 'GoodReads', 'RateBeer', 'RentTheRunway', 'Twitch-100k', 'anime', 'book-crossing',
            'lastfm', 'ml-1m', 'netflix', 'pinterest', 'steam', 'yahoo-music', 'yelp2022']


def swap(M, sel_idx, nonzero_indices, target=0.95, max_rounds=200):
    n_items = M.shape[1]
    key = lambda r, c: int(r) * n_items + int(c)
    cur = {key(r, c) for r, c in nonzero_indices}
    pos = nonzero_indices[sel_idx].copy()                  # current (row, col) of each selected entry
    done = np.zeros(len(sel_idx), bool)
    for _ in range(max_rounds):
        todo = np.flatnonzero(~done)
        if done.mean() >= target or len(todo) < 2:
            break
        todo = todo[np.random.permutation(len(todo))]
        progress = 0
        for a, b in zip(todo[0::2], todo[1::2]):
            (u1, i1), (u2, i2) = pos[a], pos[b]
            if u1 == u2 or i1 == i2:
                continue
            k1, k2 = key(u1, i2), key(u2, i1)
            if k1 in cur or k2 in cur:
                continue
            cur.discard(key(u1, i1)); cur.discard(key(u2, i2)); cur.add(k1); cur.add(k2)
            pos[a], pos[b] = (u1, i2), (u2, i1)
            done[a] = done[b] = True
            progress += 1
        if progress == 0:
            break
    orig = nonzero_indices[sel_idx][done]
    new = pos[done]
    return orig, new, float(done.mean())


def run(train_df, mode, p=0.1, n_iterations=5, n_components=50):
    has_ts = 'timestamp' in train_df.columns and train_df.timestamp.notna().all()
    train_df = train_df[['user_id', 'item_id'] + (['timestamp'] if has_ts else [])].copy().assign(rating=1.0)
    np.random.seed(42)
    df_random = train_df.copy()
    M, user_map, item_map = SP.convert_to_sparse_matrix(train_df)
    M = M.astype('float32')
    n_components = min(n_components, int(min(M.shape) / 4))
    rows, sh = [], []
    for _ in range(n_iterations):
        M_P, _, _ = SP.convert_to_sparse_matrix(df_random)
        M_P = M_P.astype('float32').tolil()
        nonzero_indices = np.array(list(zip(M.nonzero()[0], M.nonzero()[1])))
        num = int(p * len(nonzero_indices))
        sel = np.random.choice(nonzero_indices.shape[0], num, replace=False)
        if mode == 'relocate':
            R_nz = nonzero_indices[sel]
            itr = SP.sample_zero_forever(M)
            R_z = np.array([next(itr) for _ in range(num)])
            for a, b in zip(R_nz, R_z):
                M_P[b[0], b[1]] = M[a[0], a[1]]
                M_P[a[0], a[1]] = 0
            share = 1.0
        else:
            R_nz, R_z, share = swap(M, sel, nonzero_indices)
            for a in R_nz:
                M_P[a[0], a[1]] = 0
            for b in R_z:
                M_P[b[0], b[1]] = 1.0
        M_P = M_P.tocsr()
        M_P.eliminate_zeros()
        if mode == 'swap':
            assert np.array_equal(np.asarray(M_P.sum(axis=1)).ravel(), np.asarray(M.sum(axis=1)).ravel())
            assert np.array_equal(np.asarray(M_P.sum(axis=0)).ravel(), np.asarray(M.sum(axis=0)).ravel())
            assert M_P.max() == 1.0 and M_P.nnz == M.nnz
        (U, st, Vt), Sigma, Sigma_tilde = SP.compute_perturbation_impact(M, M_P, n_components, timing_flag=False)
        idx = np.concatenate([x for x in (R_z, R_nz) if x.size > 0], axis=0)
        true = np.array([M[r, c] for r, c in idx])
        pred = np.array([np.dot(U[r, :] * st, Vt[:, c]) for r, c in idx])
        rmse = np.sqrt(mean_squared_error(true, pred))
        lt, la = Sigma.diagonal(), Sigma_tilde.diagonal()
        d = np.mean(np.abs(lt - la))
        d_rel = np.mean(np.abs(lt - la) / lt)
        d_norm = np.mean(np.abs(lt - la)) / np.mean(lt)
        U_M, S_M, Vt_M = svds(M, k=n_components)
        o = np.argsort(S_M)[::-1]
        S_M, U_M, Vt_M = S_M[o], U_M[:, o], Vt_M[o, :]
        pred_svd = np.array([np.dot(U_M[r, :] * S_M, Vt_M[:, c]) for r, c in idx])
        rmse_svd = np.sqrt(mean_squared_error(true, pred_svd))
        rows.append(dict(sc_rmse_raw=rmse, svd_rmse=rmse_svd, d_spec=d, d_spec_rel=d_rel, d_spec_norm=d_norm,
                         sc_rmse_norm_iter=rmse / rmse_svd))
        sh.append(share)
    out = {k: float(np.mean([r[k] for r in rows])) for k in ['sc_rmse_raw', 'svd_rmse', 'd_spec', 'd_spec_rel', 'd_spec_norm']}
    out['sc_rmse_norm'] = out['sc_rmse_raw'] / out['svd_rmse']           # as in the main study: ratio of the means
    out['iter'] = {k: [float(r[k]) for r in rows] for k in rows[0]}
    out['swap_share'] = sh
    out['k'] = n_components
    return out


def job(ds):
    path = OUT + f'{ds}.json'
    if os.path.exists(path):
        return
    tr = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train']
    t0 = time.time()
    r = run(tr, 'swap')
    r.update(dataset=ds, seconds=time.time() - t0)
    json.dump(r, open(path, 'w'), indent=1)
    print(ds, f"{r['seconds']:.0f}s swap share {min(r['swap_share']):.3f}-{max(r['swap_share']):.3f}", flush=True)


def check(ds='lastfm'):
    import pandas as pd
    tr = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train']
    r = run(tr, 'relocate')
    st = pd.read_csv('results/exp1_study/instances.csv').set_index('instance').loc[f'{ds}__b400k_s0']
    for k, c in [('sc_rmse_norm', 'sc_rmse_norm_binary'), ('d_spec', 'd_spec_binary'), ('svd_rmse', 'svd_rmse_binary'),
                 ('sc_rmse_raw', 'sc_rmse_raw_binary')]:
        print(f'{ds} relocate {k}: {r[k]!r} stored {st[c]!r} |diff| {abs(r[k] - st[c]):.1e}')


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check(*sys.argv[2:3])
    else:
        os.makedirs(OUT, exist_ok=True)
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as p:
            p.map(job, DATASETS, chunksize=1)
