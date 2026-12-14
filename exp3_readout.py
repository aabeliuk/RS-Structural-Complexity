"""
EXPLORATORY (requested 2026-12-14). No model training. Experiment 3 rewired training files (20 main datasets,
q in {0, 0.1, 0.25, 0.5, 0.75, 1}) and the stored EASE targets (most-popular recomputed per rewired file,
results/exp3/ease_targets.csv).
On each rewired matrix, the readout code of the rank sweep (exp4_ksweep2: relocation on, 5 draws, seed 42,
the library's perturbation; k = 50; k = 200 for the 8 densest datasets): pooled recall of the removed
interactions for plain U S V', corrected U S~ V', correction only U (S~ - S) V', and item popularity; raw and as
log ratio to popularity.
Report as the H9 table: mean within-dataset Spearman (6 levels) with the target and with q, bootstrap 95% CI
over datasets (2,000, seed 0), sign counts; the stored predictors (raw RMSE_SC, SVD RMSE, normalised RMSE_SC)
recomputed the same way; paired differences; shift from q = 0 to q = 1 relative to the between-dataset SD.
  nice -n 19 python exp3_readout.py run <procs>   |   python exp3_readout.py report
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import exp1_study_analysis as A
import exp4_partB as B
import exp4_ksweep as K

SP = K.SP
OUT = 'results/exp3/readout/'
DS = K.MAIN
LEVELS = ['0', '0.1', '0.25', '0.5', '0.75', '1']


def densest8():
    d = pd.read_csv(A.OUT + 'instance_table_main.csv')
    d = d[d.instance.str.endswith('__b400k_s0')].set_index('dataset')
    return list(d.sparsity.sort_values().index[:8])


def run_df(tr, ks):
    M, _, _ = SP.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    M = M.astype('float32').tocsr()
    np.random.seed(42)
    nonzero = np.array(list(zip(M.nonzero()[0], M.nonzero()[1])))
    num = int(0.1 * len(nonzero))
    out = {str(k): [] for k in ks}
    for d in range(5):
        sel = np.random.choice(nonzero.shape[0], num, replace=False)
        R_nz = nonzero[sel]
        M_P = M.tolil()
        itr = SP.sample_zero_forever(M)
        R_z = np.array([next(itr) for _ in range(num)])
        for a, b in zip(R_nz, R_z):
            M_P[b[0], b[1]] = M[a[0], a[1]]
            M_P[a[0], a[1]] = 0
        M_P = M_P.tocsr(); M_P.eliminate_zeros()
        pop = np.asarray(M_P.sum(axis=0)).ravel().astype(float)
        for k in ks:                                   # k = 50 first
            state = np.random.get_state()
            U, s, st, Vt, kk = K.svd_nocap(M, M_P, k)
            if k != 50:
                np.random.set_state(state)
            out[str(k)].append(B.pooled(M_P, R_nz, U, Vt, {'plain': s, 'corrected': st, 'correction_only': st - s}, pop))
    return out


def job(ds):
    p = OUT + f'{ds}.json'
    if os.path.exists(p):
        return
    assert ds in DS
    ks = [50, 200] if ds in densest8() else [50]
    t0 = time.time()
    res = dict(dataset=ds, ks=ks, levels={})
    for q in LEVELS:
        tr = pd.read_pickle(f'results/exp3/rewired/{ds}__q{q}.pkl')
        res['levels'][q] = run_df(tr, ks)
    res['seconds'] = time.time() - t0
    json.dump(res, open(p, 'w'), indent=1)
    print(ds, ks, f"{res['seconds']:.0f}s", flush=True)


def boot(v):
    v = np.asarray(v, float)
    m = v[np.random.RandomState(0).randint(0, len(v), size=(2000, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def report():
    E = pd.read_csv('results/exp3/ease_targets.csv')
    E['q'] = E.q.astype(float)
    rows = []
    for ds in DS:
        j = json.load(open(OUT + f'{ds}.json'))
        for q, lv in j['levels'].items():
            for k, dr in lv.items():
                D = pd.DataFrame(dr)
                r = dict(dataset=ds, q=float(q), k=k, pop=D['pop'].mean())
                for c in ['plain', 'corrected', 'correction_only']:
                    r[f'{c}_raw'] = D[c].mean()
                    r[f'{c}_log'] = np.log(D[c] / D['pop']).mean()
                rows.append(r)
    R = pd.DataFrame(rows)
    R['pop_raw'] = R['pop']
    print('EXPLORATORY. Readouts on the Experiment 3 rewired matrices (20 main datasets x 6 levels), EASE target with the '
          'recomputed most-popular reference.\n')
    print('k = 200 datasets (8 densest by seed-0 sparsity):', densest8(), '\n')
    out, per = [], {}
    for k in ['50', '200']:
        X = R[R.k == k].merge(E[['dataset', 'q', 't_ndcg@10', 'sc_rmse_raw', 'svd_rmse', 'sc_rmse_norm']], on=['dataset', 'q'])
        scores = [f'{c}_{f}' for c in ['plain', 'corrected', 'correction_only'] for f in ['raw', 'log']] + ['pop_raw']
        if k == '50':
            scores += ['sc_rmse_raw', 'svd_rmse', 'sc_rmse_norm']
        for sc in scores:
            rt = X.groupby('dataset').apply(lambda x: spearmanr(x[sc], x['t_ndcg@10'])[0]).dropna()
            rq = X.groupby('dataset').apply(lambda x: spearmanr(x[sc], x.q)[0]).dropna()
            a, lo, hi = boot(rt); b, lo2, hi2 = boot(rq)
            q0 = X[X.q == 0].set_index('dataset')[sc]; q1 = X[X.q == 1].set_index('dataset')[sc]
            shift = ((q1 - q0) / q0.std(ddof=1)).mean()
            per[(k, sc)] = rt
            out.append(dict(k=k, score=sc + (' (stored predictor)' if sc.startswith(('sc_', 'svd_')) else ''), n=len(rt),
                            rho_target=f'{a:+.3f} [{lo:+.3f}, {hi:+.3f}]', target_neg_pos=f'{(rt < 0).sum()}/{(rt > 0).sum()}',
                            rho_q=f'{b:+.3f} [{lo2:+.3f}, {hi2:+.3f}]', q_neg_pos=f'{(rq < 0).sum()}/{(rq > 0).sum()}',
                            shift_q0_to_q1_in_between_SD=round(shift, 2)))
    print(pd.DataFrame(out).to_markdown(index=False))
    print('\nPaired differences in within-dataset Spearman with the target (bootstrap over datasets):')
    def pd_(a, b, flip=1, lab=''):
        d = (per[a] - flip * per[b]).dropna()
        m, lo, hi = boot(d)
        print(f'  {lab}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}], n = {len(d)}')
    for k in ['50', '200']:
        for f in ['raw', 'log']:
            pd_((k, f'corrected_{f}'), (k, f'plain_{f}'), lab=f'k = {k}, corrected - plain ({f})')
    for c in ['plain_log', 'corrected_log', 'correction_only_log', 'plain_raw', 'corrected_raw']:
        pd_(('50', c), ('50', 'sc_rmse_raw'), flip=-1, lab=f'k = 50, {c} - (-raw RMSE_SC) [sign-aligned]')
    R.to_csv('results/exp3/readout_values.csv', index=False)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        os.makedirs(OUT, exist_ok=True)
        with Pool(int(sys.argv[2])) as p:
            p.map(job, sorted(DS, key=lambda d: d not in densest8()), chunksize=1)
    else:
        report()
