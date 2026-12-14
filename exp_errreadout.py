"""
EXPLORATORY (requested 2026-12-14), no model training: error readout for the held-out SVD.
Loop as analytical_structural_perturbation_v2 (binary, alpha = 0 = relocation on, p = 0.1, k = 50 capped at
min(n, m) / 4, np.random.seed(42)); per draw, on the library's perturbed entries (original positions of the
relocated interactions, true 1, plus their new cells, true 0; true values from M), RMSE of three rebuilds:
  in-sample  svds(M) of the unperturbed matrix (the library's SVD RMSE)
  plain      U S V' from the SVD of M_P
  corrected  U S~ V' (the library's RMSE_SC)
and each restricted to the removed (original) entries only.
Modes: 'library' = the library's exact call sequence (svds(M) inside the loop consumes the global random
state), used to check the stored values; 'phase1' = the random state is saved/restored around svds(M), so the
draws are those of the Phase 1 readouts / rewiring readout (same code path otherwise).
  python exp_errreadout.py check | run <procs> | report
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error

import exp1_rerun as E
import exp1_study as S
import exp1_study_analysis as A

SP = E.exp1
OUT = 'results/exp4/errreadout/'
MAIN = ['Amazon_Books', 'Amazon_Grocery_and_Gourmet_Food', 'Amazon_Movies_and_TV', 'BeerAdvocate', 'Behance',
        'DianPing', 'Food', 'GoodReads', 'RateBeer', 'RentTheRunway', 'Twitch-100k', 'anime', 'book-crossing',
        'lastfm', 'ml-1m', 'netflix', 'pinterest', 'steam', 'yahoo-music', 'yelp2022']
ADDED = ['gowalla', 'foursquare_TKY', 'tmall-buy', 'retailrocket-view', 'ta-feng', 'mind', 'Amazon_Electronics',
         'KGRec-music', 'Amazon_Clothing_Shoes_and_Jewelry', 'Alibaba-iFashion']
LEVELS = ['0', '0.1', '0.25', '0.5', '0.75', '1']


def loop(train_df, n_draws, mode, k_req=50):
    df = train_df[['user_id', 'item_id']].assign(rating=1.0)
    np.random.seed(42)
    M, _, _ = SP.convert_to_sparse_matrix(df)
    M = M.astype('float32')
    k = min(k_req, int(min(M.shape) / 4))
    rows = []
    for _ in range(n_draws):
        M_P, _, _ = SP.convert_to_sparse_matrix(df)
        M_P = M_P.astype('float32').tolil()
        nonzero = np.array(list(zip(M.nonzero()[0], M.nonzero()[1])))
        num = int(0.1 * len(nonzero))
        sel = np.random.choice(nonzero.shape[0], num, replace=False)
        R_nz = nonzero[sel]
        itr = SP.sample_zero_forever(M)
        R_z = np.array([next(itr) for _ in range(num)])
        for a, b in zip(R_nz, R_z):
            M_P[b[0], b[1]] = M[a[0], a[1]]
            M_P[a[0], a[1]] = 0
        M_P = M_P.tocsr()
        (U, st, Vt), Sigma, _ = SP.compute_perturbation_impact(M, M_P, k, timing_flag=False)
        s = Sigma.diagonal()
        idx = np.concatenate([R_z, R_nz], axis=0)
        true = np.array([M[r, c] for r, c in idx])
        state = np.random.get_state()
        U_M, S_M, Vt_M = svds(M, k=k)
        if mode == 'phase1':
            np.random.set_state(state)
        o = np.argsort(S_M)[::-1]
        S_M, U_M, Vt_M = S_M[o], U_M[:, o], Vt_M[o, :]
        preds = {'corrected': np.array([np.dot(U[r, :] * st, Vt[:, c]) for r, c in idx]),
                 'plain': np.array([np.dot(U[r, :] * s, Vt[:, c]) for r, c in idx]),
                 'insample': np.array([np.dot(U_M[r, :] * S_M, Vt_M[:, c]) for r, c in idx])}
        n_z = len(R_z)
        row = {}
        for name, p in preds.items():
            row[name] = float(np.sqrt(mean_squared_error(true, p)))
            row[name + '_removed'] = float(np.sqrt(mean_squared_error(true[n_z:], p[n_z:])))
        rows.append(row)
    return rows


def check():
    inst = pd.read_csv('results/exp1_study/instances.csv').set_index('instance')
    for ds in ['lastfm', 'ml-1m']:
        tr = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train']
        R = pd.DataFrame(loop(tr, 5, 'library'))
        st = inst.loc[f'{ds}__b400k_s0']
        print(f'{ds}: corrected {R.corrected.mean()!r} vs stored raw RMSE_SC {st.sc_rmse_raw_binary!r}; '
              f'in-sample {R.insample.mean()!r} vs stored SVD RMSE {st.svd_rmse_binary!r}')
    e = json.load(open('results/exp3/ml-1m.json'))['levels']['0.5']
    tr = pd.read_pickle('results/exp3/rewired/ml-1m__q0.5.pkl')
    R = pd.DataFrame(loop(tr, 5, 'library'))
    print(f'ml-1m rewired q = 0.5: corrected {R.corrected.mean()!r} vs Exp 3 {e["sc_rmse_raw"]!r}; in-sample {R.insample.mean()!r} vs {e["svd_rmse"]!r}')


def job(task):
    kind, ds, q = task
    p = OUT + (f'{ds}.json' if kind == 'x' else f'{ds}__q{q}.json')
    if os.path.exists(p):
        return
    t0 = time.time()
    if kind == 'x':
        tr = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train']
        rows = loop(tr, 10, 'phase1')
    else:
        rows = loop(pd.read_pickle(f'results/exp3/rewired/{ds}__q{q}.pkl'), 5, 'phase1')
    json.dump(dict(dataset=ds, q=q, draws=rows, seconds=time.time() - t0), open(p, 'w'))
    print(kind, ds, q, f'{time.time() - t0:.0f}s', flush=True)


def boot(v):
    v = np.asarray(v, float)
    m = v[np.random.RandomState(0).randint(0, len(v), size=(2000, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


COLS = ['insample', 'plain', 'corrected', 'insample_removed', 'plain_removed', 'corrected_removed']


def report():
    fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
    X = pd.DataFrame({d: pd.DataFrame(json.load(open(OUT + f'{d}.json'))['draws']).mean() for d in MAIN + ADDED}).T
    X['ratio_corrected_over_plain'] = X.corrected / X.plain
    X['ratio_plain_over_insample'] = X.plain / X.insample
    X['ratio_corrected_over_insample'] = X.corrected / X.insample
    Y = fu[[A.PRIMARY]].join(X)
    cell = lambda r: f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')
    print('EXPLORATORY. Error readout for the held-out SVD (k = 50, relocation on, Phase 1 draws: 10 per dataset).\n')
    print('1. Across datasets: Spearman with the primary target\n')
    rows = []
    for c in COLS + ['ratio_corrected_over_plain', 'ratio_plain_over_insample', 'ratio_corrected_over_insample']:
        rows.append(dict(score=c, mean_30=Y[c].mean(), main_20=cell(A.corr(Y.loc[MAIN], c, A.PRIMARY)[0]),
                         added_10=cell(A.corr(Y.loc[ADDED], c, A.PRIMARY)[0]), all_30=cell(A.corr(Y, c, A.PRIMARY)[0])))
    print(pd.DataFrame(rows).to_markdown(index=False, floatfmt='.4f'))
    print('\nPer dataset (mean over draws):\n')
    print(Y.round(4).sort_values(A.PRIMARY, ascending=False).to_markdown())
    # rewiring
    E3 = pd.read_csv('results/exp3/ease_targets.csv')
    rows = []
    for d in MAIN:
        for q in LEVELS:
            r = pd.DataFrame(json.load(open(OUT + f'{d}__q{q}.json'))['draws']).mean()
            rows.append(dict(dataset=d, q=float(q), **r.to_dict()))
    W = pd.DataFrame(rows).merge(E3[['dataset', 'q', 't_ndcg@10']], on=['dataset', 'q'])
    print('\n2. Rewiring (20 datasets x 6 levels, 5 draws = the rewiring-readout draws): within-dataset Spearman\n')
    rows, per = [], {}
    for c in COLS:
        rt = W.groupby('dataset').apply(lambda x: spearmanr(x[c], x['t_ndcg@10'])[0])
        rq = W.groupby('dataset').apply(lambda x: spearmanr(x[c], x.q)[0])
        a, lo, hi = boot(rt); b, l2, h2 = boot(rq)
        q0 = W[W.q == 0].set_index('dataset')[c]; q1 = W[W.q == 1].set_index('dataset')[c]
        per[c] = rt
        rows.append(dict(score=c, rho_target=f'{a:+.3f} [{lo:+.3f}, {hi:+.3f}]', target_neg_pos=f'{(rt < 0).sum()}/{(rt > 0).sum()}',
                         rho_q=f'{b:+.3f} [{l2:+.3f}, {h2:+.3f}]', q_neg_pos=f'{(rq < 0).sum()}/{(rq > 0).sum()}',
                         shift_q0_q1_between_SD=round(((q1 - q0) / q0.std(ddof=1)).mean(), 2)))
    print(pd.DataFrame(rows).to_markdown(index=False))
    for a_, b_ in [('corrected', 'plain'), ('corrected_removed', 'plain_removed'), ('plain', 'insample'), ('corrected', 'insample')]:
        m, lo, hi = boot(per[a_] - per[b_])
        print(f'Paired, within-dataset rho with the target: {a_} - {b_}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    X.to_csv('results/exp4/errreadout_datasets.csv'); W.to_csv('results/exp4/errreadout_rewiring.csv', index=False)


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check()
    elif sys.argv[1] == 'run':
        os.makedirs(OUT, exist_ok=True)
        tasks = [('x', d, None) for d in MAIN + ADDED] + [('r', d, q) for d in MAIN for q in LEVELS]
        with Pool(int(sys.argv[2])) as p:
            p.map(job, tasks, chunksize=1)
    else:
        report()
