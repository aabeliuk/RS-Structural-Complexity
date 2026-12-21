"""
EXPLORATORY (requested 2026-12-21), no training: in-sample rank-based version of SC_rank (no perturbation).
30 datasets, seed-0 400k training matrix, binary, k = 50 (cap min(n, m)/4), the same 5 draws of H (10% of Omega) as the
main SC_rank values (exp5.metric_df: np.random.seed(42), the full draw loop incl. the perturbed SVD is replayed so the
random stream is identical; SC_rank is recomputed on the way and checked against the stored value).
  M_SVD = rank-k svds of the full training matrix M (computed once, before the seed; no perturbation).
  Per user a: H_a; candidates = H_a + all cells that are zero in M; Top_a = the |H_a| highest-scored candidates.
  Rec_in(scores) = sum_a |Top_a & H_a| / |H|  (exp4_partB.pooled with the mask M - H, same tie-break jitter).
  Popularity reference: item counts from M.
  metric = log( Rec_in(M_SVD) / Rec_in(popularity) ), dataset value = mean over the 5 draws.
Ablation ladder: row 1 SC_rank (held-out, corrected spectrum; stored), row 2 held-out with the plain spectrum
(stored, same draws), row 3 this in-sample version.
  nice -n 19 python exp_insample_rank.py run <procs> | report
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

import exp1_study_analysis as A
import exp4_partB as B
import exp5

SP = exp5.SP
OUT = 'results/exp4/insample_rank/'
MAIN, ADDED = exp5.MAIN, exp5.ADDED
ALL = MAIN + ADDED


def loop(tr, n_draws=5):
    M, _, _ = SP.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    M = M.astype('float32').tocsr()
    k = min(50, int(min(M.shape) / 4))
    U_M, S_M, Vt_M = svds(M, k=k)                      # before the seed: does not touch the draws
    o = np.argsort(S_M)[::-1]
    U_M, S_M, Vt_M = U_M[:, o], np.asarray(S_M[o], float), Vt_M[o, :]
    pop_M = np.asarray(M.sum(axis=0)).ravel().astype(float)
    np.random.seed(42)
    nonzero = np.array(list(zip(M.nonzero()[0], M.nonzero()[1])))
    num = int(0.1 * len(nonzero))
    rows = []
    for _ in range(n_draws):                           # exp5.metric_df, verbatim draw sequence
        sel = np.random.choice(nonzero.shape[0], num, replace=False)
        R_nz = nonzero[sel]
        M_P = M.tolil()
        itr = SP.sample_zero_forever(M)
        R_z = np.array([next(itr) for _ in range(num)])
        for a, b in zip(R_nz, R_z):
            M_P[b[0], b[1]] = M[a[0], a[1]]
            M_P[a[0], a[1]] = 0
        M_P = M_P.tocsr(); M_P.eliminate_zeros()
        (U, st, Vt), Sigma, _ = SP.compute_perturbation_impact(M, M_P, k, timing_flag=False)
        state = np.random.get_state()
        held = B.pooled(M_P, R_nz, U, Vt, {'corrected': np.asarray(st, float)}, np.asarray(M_P.sum(axis=0)).ravel().astype(float))
        # in-sample: mask = M without H (candidates = H_a + zeros of M), scores from M_SVD, popularity from M
        M_H = M.tolil()
        for a in R_nz:
            M_H[a[0], a[1]] = 0
        M_H = M_H.tocsr(); M_H.eliminate_zeros()
        ins = B.pooled(M_H, R_nz, U_M, Vt_M, {'svd': S_M}, pop_M)
        np.random.set_state(state)
        rows.append(dict(rec_in_svd=float(ins['svd']), rec_in_pop=float(ins['pop']),
                         metric_in=float(np.log(ins['svd'] / ins['pop'])),
                         sc_rank_check=float(np.log(held['corrected'] / held['pop']))))
    return rows, k


def job(ds):
    p = OUT + f'{ds}.json'
    if os.path.exists(p):
        return
    t0 = time.time()
    tr = pickle.load(open(f'results/exp1_study/splits/{ds}__b400k_s0.pkl', 'rb'))['train']
    rows, k = loop(tr)
    json.dump(dict(dataset=ds, k=k, draws=rows, seconds=time.time() - t0), open(p, 'w'))
    print(ds, f'{time.time() - t0:.0f}s', flush=True)


def stored(ds, var):
    f = f'results/exp4/readouts/{ds}.json' if ds in MAIN else f'results/exp4/readouts_phase2/{ds}.json'
    dr = json.load(open(f))['reloc_on']['draws'][:5]
    return float(np.mean([np.log(x[var]['R1mic'] / x['pop']['R1mic']) for x in dr]))


def report():
    fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
    idv = pd.read_csv('results/exp4/identities_values.csv')
    idv = idv[idv['mode'] == 'reloc_on'].set_index('dataset')
    X = pd.DataFrame({d: pd.DataFrame(json.load(open(OUT + f'{d}.json'))['draws']).mean() for d in ALL}).T
    X['SC_rank'] = [stored(d, 'corrected') for d in X.index]
    X['heldout_plain'] = [stored(d, 'plain') for d in X.index]
    chk = (X.sc_rank_check - X.SC_rank).abs().max()
    X['ratio_rec_in'] = X.rec_in_svd / X.rec_in_pop
    Y = fu[[A.PRIMARY, 'sparsity']].join(X).join(idv[['rho_k']])
    cell = lambda r: f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')
    print('EXPLORATORY. In-sample rank-based version of SC_rank (no perturbation): 30 datasets, k = 50, the 5 draws of H '
          '(10% of Omega) of the main SC_rank values.')
    print(f'Check: SC_rank recomputed on the same draws vs stored (first 5 Phase-1 draws): max |diff| {chk:.1e}. '
          'rho_k: identities_values.csv, relocation on.\n')
    print('Spearman [bootstrap 95% CI, 2,000, seed 0] (* = CI excludes 0).\n')
    rows = []
    lab = {'SC_rank': '1. SC_rank: held-out, corrected spectrum (stored)',
           'heldout_plain': '2. held-out, plain spectrum (stored, same draws)',
           'metric_in': '3. in-sample: log Rec_in(M_SVD) / Rec_in(pop)',
           'rec_in_svd': '   raw Rec_in(M_SVD)', 'rec_in_pop': '   raw Rec_in(pop)',
           'ratio_rec_in': '   Rec_in(M_SVD) / Rec_in(pop)'}
    for c, name in lab.items():
        rows.append({'variant': name, 'min': Y[c].min(), 'median': Y[c].median(), 'max': Y[c].max(),
                     'gain: 20 main': cell(A.corr(Y.loc[MAIN], c, A.PRIMARY)[0]),
                     'gain: 10 added': cell(A.corr(Y.loc[ADDED], c, A.PRIMARY)[0]),
                     'gain: 30': cell(A.corr(Y, c, A.PRIMARY)[0]),
                     'SC_rank: 30': cell(A.corr(Y, c, 'SC_rank')[0]) if c != 'SC_rank' else '1',
                     'sparsity: 30': cell(A.corr(Y, c, 'sparsity')[0]), 'rho_k: 30': cell(A.corr(Y, c, 'rho_k')[0])})
    T = pd.DataFrame(rows)
    print(T.to_markdown(index=False, floatfmt='.4f'))
    T.to_csv('results/exp4/insample_rank_ablation.csv', index=False)
    print('\nIn-sample metric vs SC_rank, 20 main and 10 added separately:\n')
    print(pd.DataFrame([{'set': s, 'SC_rank': cell(A.corr(Y.loc[ds], 'metric_in', 'SC_rank')[0]),
                         'held-out plain': cell(A.corr(Y.loc[ds], 'metric_in', 'heldout_plain')[0])}
                        for s, ds in [('20 main', MAIN), ('10 added', ADDED)]]).to_markdown(index=False))
    P = Y[[A.PRIMARY, 'SC_rank', 'heldout_plain', 'metric_in', 'rec_in_svd', 'rec_in_pop', 'sparsity', 'rho_k']]
    P = P.assign(group=['main' if d in MAIN else 'added' for d in P.index]).sort_values(A.PRIMARY, ascending=False)
    print('\nPer dataset (mean over the 5 draws), sorted by the gain:\n')
    print(P.round(4).to_markdown())
    P.to_csv('results/exp4/insample_rank_datasets.csv')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == 'run':
        with Pool(int(sys.argv[2])) as p:
            p.map(job, sys.argv[3:] or ALL, chunksize=1)
    else:
        report()
