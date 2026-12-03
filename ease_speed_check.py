"""
EASE speed check on one Experiment 1 rerun instance (no change to any pipeline code).

Variants, all with the same split and the same reg_weight grid {50, 250, 1000}:
  a  float64, one matrix inverse per reg_weight (what RecBole's EASE does)
  b  float32, one matrix inverse per reg_weight
  c  one symmetric eigendecomposition of the Gram matrix G = X^T X (float32), reused:
     (G + lam I)^-1 = Q diag(1 / (w + lam)) Q^T for every lam
EASE: P = (G + lam I)^-1, B = I - P / diag(P) (columnwise), diag(B) = 0, scores = X B.
reg_weight chosen on validation NDCG@10; test metrics (P/R/NDCG/MRR@10, RecBole's
definitions, full ranking, training + validation items masked for test, training items
for validation) are compared with RecBole's stored EASE result for the instance.

Usage: python ease_speed_check.py Amazon_Movies_and_TV_sample1
"""

import json
import pickle
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

K = 10
DISC = 1.0 / np.log2(np.arange(2, K + 2))


def metrics(S, X_mask, rows, items_idx, users_idx):
    """RecBole-style P/R/NDCG/MRR@10 over users with held-out rows."""
    pos = rows.groupby('u')['i'].apply(list)
    out = []
    for start in range(0, len(pos), 512):
        us = pos.index[start:start + 512].to_numpy()
        sc = S[us].copy()
        sc[X_mask[us].toarray() > 0] = -np.inf
        top = np.argpartition(-sc, K, axis=1)[:, :K]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sc, top, 1), axis=1), 1)
        for r, u in enumerate(us):
            p = set(pos[u])
            hit = np.array([t in p for t in top[r]], float)
            idcg = DISC[:min(len(p), K)].sum()
            f = np.flatnonzero(hit)
            out.append((hit.sum() / K, hit.sum() / len(p), (hit * DISC).sum() / idcg, 1 / (f[0] + 1) if len(f) else 0.0))
    return dict(zip(['precision', 'recall', 'ndcg', 'mrr'], np.mean(out, axis=0)))


def ease_B(P):
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    return B


def main(name):
    d = pickle.load(open(f'results/exp1_rerun/splits/{name}.pkl', 'rb'))
    tr, va, te, items = d['train'], d['valid'], d['test'], pd.Index(d['items'])
    users = pd.Index(sorted(set(tr.user_id) | set(va.user_id) | set(te.user_id)))
    enc = lambda df: pd.DataFrame({'u': users.get_indexer(df.user_id), 'i': items.get_indexer(df.item_id)})
    T, V, E = enc(tr), enc(va), enc(te)
    X = sp.csr_matrix((np.ones(len(T)), (T.u, T.i)), shape=(len(users), len(items)))
    X.data[:] = 1.0
    XV = X + sp.csr_matrix((np.ones(len(V)), (V.u, V.i)), shape=X.shape)
    regs = [50, 250, 1000]
    res = {}
    for variant in ['a float64 inverse', 'b float32 inverse', 'c float32 eigendecomposition']:
        t0 = time.time()
        dt = np.float64 if variant.startswith('a') else np.float32
        G = (X.T @ X).toarray().astype(dt)
        if variant.startswith('c'):
            w, Q = np.linalg.eigh(G)
        best = None
        for lam in regs:
            if variant.startswith('c'):
                P = (Q / (w + lam)) @ Q.T
            else:
                Gl = G.copy()
                Gl[np.diag_indices_from(Gl)] += lam
                P = np.linalg.inv(Gl)
            B = ease_B(P)
            S = (X @ B).astype(np.float64)
            v = metrics(S, X, V, items, users)['ndcg']
            if best is None or v > best[0]:
                best = (v, lam, S)
        test = metrics(best[2], XV, E, items, users)
        res[variant] = dict(seconds=time.time() - t0, reg_weight=best[1], valid_ndcg=best[0], **test)
        print(variant, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in res[variant].items()}, flush=True)
    stored = json.load(open(f'results/exp1_rerun/runs/{name}__EASE.json'))
    print('RecBole stored EASE:', {k: stored[k] for k in ['precision', 'recall', 'ndcg', 'mrr', 'ease_reg_weight', 'seconds']})
    ref = res['a float64 inverse']
    for v, r in res.items():
        dev = max(abs(r[m] - ref[m]) for m in ['precision', 'recall', 'ndcg', 'mrr'])
        dev_stored = max(abs(r[m] - stored[m]) for m in ['precision', 'recall', 'ndcg', 'mrr'])
        print(f"{v}: max deviation from (a) {dev:.2e}, from RecBole stored {dev_stored:.2e}, "
              f"same reg_weight as (a): {r['reg_weight'] == ref['reg_weight']}, time {r['seconds']:.0f}s")
    pd.DataFrame(res).T.to_csv(f'results/exp1_rerun/ease_speed_{name}.csv')


if __name__ == '__main__':
    main(sys.argv[1])
