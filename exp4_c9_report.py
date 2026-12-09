"""Experiment 4, C9 report (fourth amendment): exploratory, 20 main datasets."""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import exp1_study_analysis as A

DS = A.pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0).index.tolist()
MET = {'d_spec': ('d_spec_binary', '+'), 'd_spec_rel': (None, '+'), 'd_spec_norm': (None, '+'),
       'sc_rmse_raw': ('sc_rmse_raw_binary', '-'), 'svd_rmse': ('svd_rmse_binary', ''), 'sc_rmse_norm': ('sc_rmse_norm_binary', '-')}


def cell(r):
    return f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')


def main():
    ds = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0)
    it = pd.read_csv(A.OUT + 'instance_table_main.csv')
    s0 = it[it.instance.str.endswith('__b400k_s0')].set_index('dataset')
    c9 = {d: json.load(open(f'results/exp4/c9/{d}.json')) for d in DS}
    V = pd.DataFrame({m: {d: c9[d][m] for d in DS} for m in MET})
    # relocation versions (main-study perturbation) on the seed-0 instance: stored, plus d_spec_rel/norm from Exp 3 q = 0
    e3 = {d: json.load(open(f'results/exp3/{d}.json'))['levels'] for d in DS}
    R = pd.DataFrame({m: {d: (s0.loc[d, c] if c else e3[d]['0'][m]) for d in DS} for m, (c, _) in MET.items()})
    c8 = pd.Series({d: e3[d]['0']['d_spec'] - e3[d]['1']['d_spec'] for d in DS}, name='C8')
    print('EXPERIMENT 4, C9 (degree-preserving swap perturbation). Exploratory, 20 main datasets; seed-0 instance; '
          'targets = stored dataset values (mean over seeds). * = CI excludes 0.\n')
    print('Swap share achieved per perturbation: min', round(min(min(c9[d]['swap_share']) for d in DS), 3), 'max',
          round(max(max(c9[d]['swap_share']) for d in DS), 3), '\n')
    print('1. Per dataset: C9 (swap) next to the relocation version\n')
    t = pd.concat({'swap': V, 'relocation': R}, axis=1).swaplevel(axis=1)[[(m, k) for m in MET for k in ('swap', 'relocation')]]
    t.columns = [f'{m} {k}' for m, k in t.columns]
    print(t.round(4).to_markdown())
    for c in ['log_best_random_ndcg@10']:
        assert c in ds
    tg = {A.PRIMARY: 'log(best/MP) [primary]', 'log_best_random_ndcg@10': 'log(best/random)',
          'best_test_ndcg@10': 'raw best NDCG@10 [exploratory]'}
    X = ds.join(V.add_prefix('c9_')).join(R.add_prefix('rel_')).join(c8)
    print('\n2a. Spearman with three targets\n')
    rows = [{'metric': m, 'predicted (primary)': MET[m][1], **{lab: cell(A.corr(X, f'c9_{m}', t)[0]) for t, lab in tg.items()}} for m in MET]
    print(pd.DataFrame(rows).to_markdown(index=False))
    print('\n2b. Primary-target family, all 8 metric and cutoff combinations\n')
    combos = [f'log_best_mp_{m}@{K}' for K in (10, 20) for m in ['precision', 'recall', 'ndcg', 'mrr']]
    rows = [{'metric': m, **{c.replace('log_best_mp_', ''): cell(A.corr(X, f'c9_{m}', c)[0]) for c in combos}} for m in MET]
    print(pd.DataFrame(rows).to_markdown(index=False))
    print('\n3. Relations, partials, leave-one-out\n')
    rows = []
    for m in MET:
        x = f'c9_{m}'
        loo = [spearmanr(X.drop(d)[x], X.drop(d)[A.PRIMARY])[0] for d in X.index]
        rows.append({'metric': m, 'Gini': f"{A.corr(X, x, 'gini_item_pop')[0]['rho']:+.2f}",
                     'sparsity': f"{A.corr(X, x, 'sparsity')[0]['rho']:+.2f}",
                     'inter/user': f"{A.corr(X, x, 'mean_inter_per_user')[0]['rho']:+.2f}",
                     'relocation version': cell(A.corr(X, x, f'rel_{m}')[0]), 'C8': cell(A.corr(X, x, 'C8')[0]),
                     'partial Gini': cell(A.corr(X, x, A.PRIMARY, ['gini_item_pop'])[0]),
                     'partial sparsity': cell(A.corr(X, x, A.PRIMARY, ['sparsity'])[0]),
                     'partial both': cell(A.corr(X, x, A.PRIMARY, ['gini_item_pop', 'sparsity'])[0]),
                     'LOO range': f'{min(loo):+.2f} to {max(loo):+.2f}'})
    print(pd.DataFrame(rows).to_markdown(index=False))
    print('\n4. SD across the 5 perturbations relative to the SD across datasets (median over datasets)\n')
    rows = []
    for m in MET:
        key = 'sc_rmse_norm_iter' if m == 'sc_rmse_norm' else m
        sd = pd.Series({d: np.std(c9[d]['iter'][key], ddof=1) for d in DS})
        rows.append(dict(metric=m, ratio=round(sd.median() / V[m].std(ddof=1), 4)))
    print(pd.DataFrame(rows).to_markdown(index=False))
    print('\n5. Reproduction check: see results/exp4/c9_reproduction_check.txt')
    V.to_csv('results/exp4/c9_values.csv')


if __name__ == '__main__':
    main()
