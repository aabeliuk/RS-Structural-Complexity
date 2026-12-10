"""
Experiment 4, Phase 2 (final amendment, 2026-12-10): confirmation on the 10 added datasets, seed-0 instance,
same settings and code as Phase 1.
  H10a  C6-gain, k = 50, corrected singular values (exp4_c67.c6, removal seeds 0..4, mean of the log ratios)
  H10b  C8 d_spec_norm: d_spec_norm(M) - d_spec_norm(M_null), M_null = Experiment 3 rewiring at q = 1
        (exp3_rewire.rewire, seed 0), predictors as in the main study (exp3_rewire.predictors)
Alignment check per dataset: the seed-0 training matrix with the same predictor code reproduces the stored
normalised RMSE_SC and d_spec of the main study; the null satisfies the Experiment 3 invariants.
  nice -n 19 python exp4_phase2.py run [procs]   |   python exp4_phase2.py report
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import exp1_study as S
import exp1_study_analysis as A
import exp3_rewire as R3
import exp4_c67 as C

OUT = 'results/exp4/phase2/'
ADDED = ['gowalla', 'foursquare_TKY', 'tmall-buy', 'retailrocket-view', 'ta-feng', 'mind', 'Amazon_Electronics',
         'KGRec-music', 'Amazon_Clothing_Shoes_and_Jewelry', 'Alibaba-iFashion']


def job(ds):
    path = OUT + f'{ds}.json'
    if os.path.exists(path):
        return
    t0 = time.time()
    sp = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))
    files, stats = R3.rewire(sp)
    null = files[1]
    null.to_pickle(OUT + f'{ds}__null_q1.pkl')
    inv = R3.check(sp['train'], null, sp, sp['items'])
    assert all(inv[k] for k in ['users_counts_equal', 'item_counts_equal', 'no_duplicates', 'no_overlap_valid_test',
                                'same_rows_index', 'item_popularity_ranking_equal']), (ds, inv)
    pM, pN = R3.predictors(sp['train']), R3.predictors(null)
    st = pd.read_csv('results/exp1_study/instances.csv').set_index('instance').loc[f'{ds}__b400k_s0']
    align = dict(sc_rmse_norm_diff=abs(pM['sc_rmse_norm'] - st.sc_rmse_norm_binary), d_spec_diff=abs(pM['d_spec'] - st.d_spec_binary))
    M = C.matrix(sp['train'])
    reps = [C.c6(M, 50, np.random.RandomState(rep)) for rep in C.REPS]
    res = dict(dataset=ds, rewire=stats[1], retained_share_q1=inv['retained_share'], alignment=align,
               predictors_M=pM, predictors_null=pN, c6_reps=reps,
               H10a=float(np.mean([np.log(r['sigma_c'] / r['sigma_c_mostpop']) for r in reps])),
               c6_gain_uncorrected=float(np.mean([np.log(r['sigma_c_uncorrected'] / r['sigma_c_mostpop']) for r in reps])),
               H10b=pM['d_spec_norm'] - pN['d_spec_norm'], C8_d_spec=pM['d_spec'] - pN['d_spec'],
               C8_d_spec_rel=pM['d_spec_rel'] - pN['d_spec_rel'], seconds=time.time() - t0)
    json.dump(res, open(path, 'w'), indent=1, default=float)
    print(ds, f"{res['seconds']:.0f}s", 'alignment', align, flush=True)


def cell(r):
    return f"{r['rho']:+.3f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')


def report():
    fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
    P2 = pd.DataFrame({d: json.load(open(OUT + f'{d}.json')) for d in ADDED}).T
    print('EXPERIMENT 4, PHASE 2 (confirmatory), 10 added datasets, seed-0 instance.\n')
    print('Alignment check (recomputed vs stored main-study predictors on the seed-0 matrix):')
    al = pd.DataFrame(list(P2.alignment), index=P2.index)
    print(al.to_markdown(floatfmt='.1e'))
    print(f"All within 1e-12: {bool((al.max(axis=1) < 1e-12).all())}; null invariants asserted for every dataset; "
          f"retained share at q = 1: {', '.join(f'{d} {v:.3f}' for d, v in P2.retained_share_q1.items())}\n")
    X = fu.loc[ADDED, [A.PRIMARY, 'gini_item_pop', 'entropy_item_pop', 'sc_rmse_norm_binary', 'sparsity']].join(
        P2[['H10a', 'H10b', 'c6_gain_uncorrected', 'C8_d_spec', 'C8_d_spec_rel']].astype(float))
    print('Per-dataset values:\n')
    print(X.round(4).to_markdown())
    rows, ps = [], []
    for h in ['H10a', 'H10b']:
        r, _ = A.corr(X, h, A.PRIMARY)
        rows.append(dict(test=h, candidate={'H10a': 'C6-gain, k = 50, corrected', 'H10b': 'C8 d_spec_norm, null q = 1'}[h],
                         n=r['n'], rho=r['rho'], ci_lo=r['lo'], ci_hi=r['hi'], p=r['p']))
        ps.append(r['p'])
    ps = np.array(ps)
    o = np.argsort(ps); adj = np.empty(2); run = 0
    for rk, i in enumerate(o):
        run = max(run, min(1, (2 - rk) * ps[i])); adj[i] = run
    T = pd.DataFrame(rows)
    T['p_holm'] = adj
    T['supported'] = (T.p_holm < 0.05) & (T.rho > 0)
    print('\nPRIMARY (confirmatory, Holm over the two)\n')
    print(T.to_markdown(index=False, floatfmt='.4f'))
    print('\nFor comparison only, same 10 datasets:\n')
    comp = {'gini_item_pop': 'popularity Gini', 'entropy_item_pop': 'popularity entropy', 'sc_rmse_norm_binary': 'normalised RMSE_SC',
            'c6_gain_uncorrected': 'C6-gain uncorrected (k = 50)', 'C8_d_spec': 'C8 plain d_spec', 'C8_d_spec_rel': 'C8 d_spec_rel'}
    print(pd.DataFrame([dict(variable=l, rho_with_target=cell(A.corr(X, k, A.PRIMARY)[0])) for k, l in comp.items()]).to_markdown(index=False))
    # pooled 30
    V1 = pd.read_csv('results/exp4/phase1_values.csv', index_col=0)
    pooled = pd.concat([V1[['C6-gain (k=50)', 'C8 d_spec_norm']].rename(columns={'C6-gain (k=50)': 'H10a', 'C8 d_spec_norm': 'H10b'}),
                        P2[['H10a', 'H10b']].astype(float)])
    Y = fu[[A.PRIMARY, 'gini_item_pop', 'sparsity']].join(pooled)
    assert len(Y.dropna()) == 30
    print('\nPOOLED OVER ALL 30 DATASETS (mixes exploratory [20] and confirmatory [10] data)\n')
    print(pd.DataFrame([dict(candidate=h, target=cell(A.corr(Y, h, A.PRIMARY)[0]),
                             partial_gini=cell(A.corr(Y, h, A.PRIMARY, ['gini_item_pop'])[0]),
                             partial_sparsity=cell(A.corr(Y, h, A.PRIMARY, ['sparsity'])[0])) for h in ['H10a', 'H10b']]).to_markdown(index=False))
    print(f"\nCorrelation between the two candidates (30 datasets): {cell(A.corr(Y, 'H10a', 'H10b')[0])}; "
          f"on the 10 added datasets: {cell(A.corr(X, 'H10a', 'H10b')[0])}")
    T.to_csv('results/exp4/phase2_primary.csv', index=False)
    X.to_csv('results/exp4/phase2_values.csv')


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        os.makedirs(OUT, exist_ok=True)
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as p:
            p.map(job, ADDED, chunksize=1)
    else:
        report()
