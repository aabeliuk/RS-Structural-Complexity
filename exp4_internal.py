"""
EXPLORATORY (requested 2026-12-10): internal gain over most-popular for ItemKNN and EASE trained on M_R,
on all 30 datasets (seed-0 training matrix), with the same removal splits and recovery definition as C6
(exp4_c67: p = 0.1 removal, seeds 0..4; recovered = removed items of the user in the per-user top L_u among
items not in M_R; gain = log(sigma_c / sigma_c of most-popular), mean over the 5 splits).
  ItemKNN   cosine similarity of item columns of M_R, top 100 neighbours per item (RecBole defaults k = 100,
            shrink 0), scores X_R @ W.
  EASE      G = X_R^T X_R + reg I, B = G^{-1} / -diag(G^{-1}), zero diagonal; reg_weight = the main-study choice
            of the seed-0 instance; GPU (float32, Cholesky) up to 25,000 items, else CPU float32 (np.linalg.inv,
            as RecBole).
  C6        recomputed with exp4_c67.c6 for its compute time (checked against the stored value).
  nice -n 19 python exp4_internal.py run [procs]   |   python exp4_internal.py report
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.sparse as sp

import exp1_study as S
import exp1_study_analysis as A
import exp4_c67 as C

OUT = 'results/exp4/internal/'
DS = C.DATASETS + ['gowalla', 'foursquare_TKY', 'tmall-buy', 'retailrocket-view', 'ta-feng', 'mind', 'Amazon_Electronics',
                   'KGRec-music', 'Amazon_Clothing_Shoes_and_Jewelry', 'Alibaba-iFashion']


def itemknn_W(M_R, k=100):
    X = M_R.tocsc().astype(np.float32)
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel())
    Xn = X.multiply(1.0 / np.maximum(norms, 1e-12)).tocsc()
    Sim = (Xn.T @ Xn).tocsc()
    Sim.setdiag(0)
    Sim.eliminate_zeros()
    rows, cols, vals = [], [], []
    for j in range(Sim.shape[1]):
        a, b = Sim.indptr[j], Sim.indptr[j + 1]
        if b - a == 0:
            continue
        v, r = Sim.data[a:b], Sim.indices[a:b]
        if len(v) > k:
            top = np.argpartition(-v, k - 1)[:k]
            v, r = v[top], r[top]
        rows.append(r); cols.append(np.full(len(r), j)); vals.append(v)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=Sim.shape)


def ease_B(M_R, reg):
    X = M_R.astype(np.float32)
    n = X.shape[1]
    if n <= 25000:
        import torch
        if torch.cuda.is_available():
          try:
            dev = torch.device('cuda')
            G = torch.tensor((X.T @ X).toarray(), dtype=torch.float32, device=dev)
            G.diagonal().add_(reg)
            L = torch.linalg.cholesky(G); del G
            P = torch.cholesky_inverse(L); del L
            P.div_(-torch.diagonal(P).clone()); P.fill_diagonal_(0.0)
            B = P.cpu().numpy(); del P
            torch.cuda.empty_cache()
            return B, 'gpu'
          except torch.OutOfMemoryError:            # GPU shared with other jobs: fall back to the CPU path
            torch.cuda.empty_cache()
    G = (X.T @ X).toarray().astype(np.float32)
    G[np.diag_indices(n)] += reg
    P = np.linalg.inv(G); del G
    B = P / (-np.diag(P)); np.fill_diagonal(B, 0.0)
    return B, 'cpu'


def job(ds):
    path = OUT + f'{ds}.json'
    if os.path.exists(path):
        return
    M = C.matrix(pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train'])
    reg = int(json.load(open(f'results/exp1_study/runs/{ds}__b400k_s0__EASE.json'))['ease_reg_weight'])
    reps, t = [], {'C6': 0.0, 'ItemKNN': 0.0, 'EASE': 0.0}
    for rep in C.REPS:
        t0 = time.time()
        c6 = C.c6(M, 50, np.random.RandomState(rep))
        t['C6'] += time.time() - t0
        M_R, (Rm,) = C.split(M, np.random.RandomState(rep), 1)          # the same split as inside c6
        pop = np.asarray(M_R.sum(axis=0)).ravel()
        mp = C.recovery(M_R, Rm, lambda uu: np.tile(pop - np.arange(M.shape[1]) * 1e-9, (len(uu), 1)))
        assert abs(mp - c6['sigma_c_mostpop']) < 1e-12
        t0 = time.time()
        W = itemknn_W(M_R)
        knn = C.recovery(M_R, Rm, lambda uu: (M_R[uu] @ W).toarray())
        t['ItemKNN'] += time.time() - t0
        t0 = time.time()
        B, where = ease_B(M_R, reg)
        ease = C.recovery(M_R, Rm, lambda uu: M_R[uu].astype(np.float32) @ B)
        del B
        t['EASE'] += time.time() - t0
        reps.append(dict(c6=c6['sigma_c'], mostpop=mp, itemknn=knn, ease=ease, ease_device=where))
    res = dict(dataset=ds, n_items=M.shape[1], reg=reg, reps=reps, seconds=t,
               gain_c6=float(np.mean([np.log(r['c6'] / r['mostpop']) for r in reps])),
               gain_itemknn=float(np.mean([np.log(r['itemknn'] / r['mostpop']) for r in reps])),
               gain_ease=float(np.mean([np.log(r['ease'] / r['mostpop']) for r in reps])))
    json.dump(res, open(path, 'w'), indent=1)
    print(ds, {k: round(v) for k, v in t.items()}, flush=True)


def report():
    fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
    R = pd.DataFrame({d: json.load(open(OUT + f'{d}.json')) for d in DS}).T
    V1 = pd.read_csv('results/exp4/phase1_values.csv', index_col=0)['C6-gain (k=50)']
    V2 = pd.read_csv('results/exp4/phase2_values.csv', index_col=0)['H10a']
    stored = pd.concat([V1, V2])
    dev = (R.gain_c6.astype(float) - stored.loc[R.index]).abs().max()
    X = fu[[A.PRIMARY]].join(R[['gain_c6', 'gain_itemknn', 'gain_ease']].astype(float))
    X['main'] = X.index.isin(C.DATASETS)
    print('EXPLORATORY. Internal gain over most-popular on the C6 removal splits (5 splits, p = 0.1), 30 datasets.')
    print(f'C6-gain recomputed in this run vs the stored Phase 1/2 values: max |difference| {dev:.1e}\n')
    rows = []
    for k, lab in [('gain_c6', 'C6-gain (SVD k = 50, corrected)'), ('gain_itemknn', 'ItemKNN internal gain'), ('gain_ease', 'EASE internal gain')]:
        row = dict(score=lab)
        for name, d in [('all 30', X), ('20 main', X[X.main]), ('10 added', X[~X.main])]:
            row[name] = f"{A.corr(d, k, A.PRIMARY)[0]['rho']:+.3f} [{A.corr(d, k, A.PRIMARY)[0]['lo']:+.2f}, {A.corr(d, k, A.PRIMARY)[0]['hi']:+.2f}]"
        rows.append(row)
    print(pd.DataFrame(rows).to_markdown(index=False))
    # paired differences in rho (bootstrap over datasets, same resamples)
    from scipy.stats import spearmanr
    idx = np.random.RandomState(0).randint(0, len(X), size=(2000, len(X)))
    def bs(k):
        a, y = X[k].to_numpy(), X[A.PRIMARY].to_numpy()
        return np.array([spearmanr(a[i], y[i])[0] for i in idx])
    b = {k: bs(k) for k in ['gain_c6', 'gain_itemknn', 'gain_ease']}
    print('\nPaired differences in Spearman with the target (all 30; bootstrap over datasets, same resamples):')
    for a_, c_ in [('gain_ease', 'gain_c6'), ('gain_itemknn', 'gain_c6'), ('gain_ease', 'gain_itemknn')]:
        r = spearmanr(X[a_], X[A.PRIMARY])[0] - spearmanr(X[c_], X[A.PRIMARY])[0]
        lo, hi = np.nanpercentile(b[a_] - b[c_], [2.5, 97.5])
        print(f'  {a_} - {c_}: {r:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    print('\nCorrelations among the three internal gains (all 30):')
    print(X[['gain_c6', 'gain_itemknn', 'gain_ease']].corr(method='spearman').round(3).to_markdown())
    T = pd.DataFrame(list(R.seconds), index=R.index)
    print('\nCompute time per dataset (seconds, 5 splits; includes the recovery scoring):')
    print(T.describe().loc[['mean', '50%', 'max']].round(0).to_markdown())
    print('total hours:', (T.sum() / 3600).round(2).to_dict(), '| EASE device:',
          pd.Series([r['ease_device'] for v in R.reps for r in v]).value_counts().to_dict())
    print('\nPer dataset:\n')
    print(X.drop(columns='main').join(T.round(0)).sort_values(A.PRIMARY, ascending=False).round(3).to_markdown())
    X.to_csv('results/exp4/internal_gains.csv')


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        os.makedirs(OUT, exist_ok=True)
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as p:
            p.map(job, DS, chunksize=1)
    else:
        report()
