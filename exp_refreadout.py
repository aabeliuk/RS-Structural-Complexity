"""
EXPLORATORY (requested 2026-12-18), no training: error readouts against non-personalised references.
Same perturbations as the ablation table (exp_errreadout.loop, mode 'phase1'): seed-0 training matrix, binary,
k = 50 (cap min(n, m)/4), p = 0.1, relocation on, np.random.seed(42), 10 draws, random state saved/restored around
the extra svds(M). H = the hidden entries (original positions of the relocated interactions, true value 1).
Per draw, on H:
  corrected  M~ = U S~ V' (RMSE_SC);   plain  M^ = U S V'          (checked against the stored ablation table)
  rank1      s_1 u_1 v_1' of M^P;      rank1_corr  s~_1 u_1 v_1'
  pop        c * pop_j, pop_j = column sum of M^P, c = argmin sum over non-zero entries of M^P of (1 - c pop_j)^2
RMSE of each and the mean reconstructed value of corrected and rank1 on H.
Dataset value = mean over draws; ratios of the dataset means. Gain = log(best / most-popular) NDCG@10 (primary).
  nice -n 19 python exp_refreadout.py run <procs> | report
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import exp1_study as S
import exp1_study_analysis as A
import exp_errreadout as R

SP = R.SP
OUT = 'results/exp4/refreadout/'
ALL = R.MAIN + R.ADDED


def loop(train_df, n_draws=10, k_req=50):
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
        # the ablation loop's extra svds(M) runs between saved/restored random states: no effect on the draws, omitted
        r, c = R_nz[:, 0], R_nz[:, 1]                 # H: hidden entries, true value 1
        Ur, Vc = U[r], Vt[:, c].T
        j1 = int(np.argmax(s))
        pop = np.asarray(M_P.sum(axis=0)).ravel().astype(float)
        nzc = M_P.nonzero()[1]
        cal = pop[nzc].sum() / (pop[nzc] ** 2).sum()
        preds = {'corrected': np.einsum('ij,j,ij->i', Ur, st, Vc), 'plain': np.einsum('ij,j,ij->i', Ur, s, Vc),
                 'rank1': Ur[:, j1] * s[j1] * Vc[:, j1], 'rank1_corr': Ur[:, j1] * st[j1] * Vc[:, j1], 'pop': cal * pop[c]}
        row = {f'rmse_{n}': float(np.sqrt(np.mean((1.0 - p) ** 2))) for n, p in preds.items()}
        row.update(mean_corrected=float(preds['corrected'].mean()), mean_plain=float(preds['plain'].mean()),
                   mean_rank1=float(preds['rank1'].mean()), pop_scale=float(cal))
        rows.append(row)
    return rows


def job(ds):
    p = OUT + f'{ds}.json'
    if os.path.exists(p):
        return
    t0 = time.time()
    tr = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train']
    json.dump(dict(dataset=ds, draws=loop(tr), seconds=time.time() - t0), open(p, 'w'))
    print(ds, f'{time.time() - t0:.0f}s', flush=True)


def report():
    fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
    idv = pd.read_csv('results/exp4/identities_values.csv')
    idv = idv[idv['mode'] == 'reloc_on'].set_index('dataset')
    X = pd.DataFrame({d: pd.DataFrame(json.load(open(OUT + f'{d}.json'))['draws']).mean() for d in ALL}).T
    old = pd.DataFrame({d: pd.DataFrame(json.load(open(R.OUT + f'{d}.json'))['draws']).mean() for d in ALL}).T
    chk = max((X.rmse_corrected - old.corrected_removed).abs().max(), (X.rmse_plain - old.plain_removed).abs().max())
    for m in ('corrected', 'plain'):
        X[f'{m}/rank1'] = X[f'rmse_{m}'] / X.rmse_rank1
        X[f'log {m}/rank1'] = np.log(X[f'{m}/rank1'])
        X[f'{m}/pop'] = X[f'rmse_{m}'] / X.rmse_pop
        X[f'log {m}/pop'] = np.log(X[f'{m}/pop'])
    X['corrected/rank1_corr'] = X.rmse_corrected / X.rmse_rank1_corr
    X['mean M~ / mean rank1 on H'] = X.mean_corrected / X.mean_rank1
    rk = ['rho_k']
    Y = fu[[A.PRIMARY, 'sparsity']].join(X).join(idv[[rk[0]]].rename(columns={rk[0]: 'rho_k'}))
    cell = lambda r: f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')
    ratios = ['corrected/rank1', 'log corrected/rank1', 'corrected/pop', 'log corrected/pop', 'plain/rank1', 'log plain/rank1',
              'plain/pop', 'log plain/pop', 'corrected/rank1_corr', 'mean M~ / mean rank1 on H']
    print('EXPLORATORY. Error readouts against non-personalised references, 30 datasets, k = 50, p = 0.1, relocation on, '
          'the 10 draws of the ablation table; H = hidden entries (true 1).')
    print(f'Check: RMSE on H of M~ and M^ vs the stored ablation table (corrected_removed, plain_removed): max |diff| {chk:.1e}. '
          f'rho_k: identities_values.csv, relocation on.\n')
    rows = []
    for c in ratios + ['rmse_rank1', 'rmse_rank1_corr', 'rmse_pop']:
        rows.append({'quantity': c, 'min': Y[c].min(), 'median': Y[c].median(), 'max': Y[c].max(),
                     'gain: 20 main': cell(A.corr(Y.loc[R.MAIN], c, A.PRIMARY)[0]), 'gain: 10 added': cell(A.corr(Y.loc[R.ADDED], c, A.PRIMARY)[0]),
                     'gain: 30': cell(A.corr(Y, c, A.PRIMARY)[0]), 'sparsity: 30': cell(A.corr(Y, c, 'sparsity')[0]),
                     'rho_k: 30': cell(A.corr(Y, c, 'rho_k')[0])})
    print('Spearman [bootstrap 95% CI, 2,000, seed 0] (* = CI excludes 0); log ratios have the same Spearman as the ratios.\n')
    print(pd.DataFrame(rows).to_markdown(index=False, floatfmt='.4f'))
    T = old.rename(columns=lambda c: 'ablation: ' + c)[['ablation: insample_removed', 'ablation: plain_removed', 'ablation: corrected_removed']]
    T = fu[[A.PRIMARY]].join(T).join(X[['rmse_rank1', 'rmse_rank1_corr', 'rmse_pop', 'corrected/rank1', 'corrected/pop',
                                         'plain/rank1', 'plain/pop', 'mean M~ / mean rank1 on H']].rename(columns=lambda c: 'new: ' + c))
    T = T.sort_values(A.PRIMARY, ascending=False)
    print('\nAblation table (RMSE on the hidden entries) with the new columns, per dataset, sorted by the gain:\n')
    print(T.round(4).to_markdown())
    T.to_csv('results/exp4/refreadout_table.csv')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == 'run':
        with Pool(int(sys.argv[2])) as p:
            p.map(job, ALL, chunksize=1)
    else:
        report()
