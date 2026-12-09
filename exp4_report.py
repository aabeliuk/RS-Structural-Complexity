"""
Experiment 4, Phase 1 report (EXP4_DESIGN.md with its three amendments): candidates C1 to C8 and their
variants on the 20 main datasets. Target, popularity Gini, sparsity, interactions per user, SVD RMSE and
normalised RMSE_SC: the stored main-study dataset values (mean over seeds). Candidates: seed-0 instance.
Per candidate: value per dataset; Spearman with the target (bootstrap 95% CI, 2,000 resamples, seed 0);
Spearman with Gini, sparsity, interactions per user, SVD RMSE, normalised RMSE_SC; partial Spearman with
the target controlling for Gini; SD across the 5 perturbations relative to the SD across datasets
(median per-dataset SD / SD of the dataset values).
C8 and variants also: partials controlling for sparsity and for Gini + sparsity; leave-one-out range;
q = 0.5 as the null; excluding datasets retaining > 15% of their interactions at q = 1.
Nothing on the 10 added datasets.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import exp1_study_analysis as A

DS = ['Amazon_Books', 'Amazon_Grocery_and_Gourmet_Food', 'Amazon_Movies_and_TV', 'BeerAdvocate', 'Behance',
      'DianPing', 'Food', 'GoodReads', 'RateBeer', 'RentTheRunway', 'Twitch-100k', 'anime', 'book-crossing',
      'lastfm', 'ml-1m', 'netflix', 'pinterest', 'steam', 'yahoo-music', 'yelp2022']
COV = {'gini_item_pop': 'Gini', 'sparsity': 'sparsity', 'mean_inter_per_user': 'inter/user',
       'svd_rmse_binary': 'SVD RMSE', 'sc_rmse_norm_binary': 'RMSE_SC norm'}


def candidates():
    vals, sds = {}, {}

    def put(name, ds, v, sd=np.nan):
        vals.setdefault(name, {})[ds] = v
        sds.setdefault(name, {})[ds] = sd
    for ds in DS:
        r = json.load(open(f'results/exp4/{ds}.json'))
        for k in (50, 20):
            M, N = r[f'M_k{k}'], r[f'null_k{k}']
            for side in ('right', 'left'):
                tag = f'{side}, k={k}'
                put(f'C1 S ({tag})', ds, M[f'S_{side}'], np.std(M[f'S_{side}_iter'], ddof=1))
                diff = np.array(M[f'S_{side}_iter']) - np.array(N[f'S_{side}_iter'])
                put(f'C2 S(M)-S(null) ({tag})', ds, M[f'S_{side}'] - N[f'S_{side}'], np.std(diff, ddof=1))
        M, N = r['M_k50'], r['null_k50']
        put('C3 RMSE_SC_norm(null)-RMSE_SC_norm(M)', ds, N['sc_rmse_norm'] - M['sc_rmse_norm'],
            np.hypot(N['sd_sc_rmse_norm'], M['sd_sc_rmse_norm']))
        put('C4 EV(M)-EV(null)', ds, M['EV'] - N['EV'], 0.0)
        put('C5 1-cos(s[2..k], s_P[2..k])', ds, M['C5'], np.std(M['C5_iter'], ddof=1))
        c = json.load(open(f'results/exp4/c67/{ds}.json'))['reps']
        for k in (50, 200):
            g = [np.log(x[f'sigma_c_k{k}'] / x[f'sigma_c_mostpop_k{k}']) for x in c]
            gu = [np.log(x[f'sigma_c_uncorrected_k{k}'] / x[f'sigma_c_mostpop_k{k}']) for x in c]
            put(f'C6-gain (k={k})', ds, np.mean(g), np.std(g, ddof=1))
            put(f'C6-gain uncorrected (k={k})', ds, np.mean(gu), np.std(gu, ddof=1))
            put(f'C6 sigma_c (k={k})', ds, np.mean([x[f'sigma_c_k{k}'] for x in c]), np.std([x[f'sigma_c_k{k}'] for x in c], ddof=1))
        put('C7 Pearson', ds, np.mean([x['C7_pearson'] for x in c]), np.std([x['C7_pearson'] for x in c], ddof=1))
        put('C7 cosine', ds, np.mean([x['C7_cosine'] for x in c]), np.std([x['C7_cosine'] for x in c], ddof=1))
        vp = f'results/exp4/variants/{ds}.json'
        if os.path.exists(vp):
            v = json.load(open(vp))
            for k in (50, 200):
                for stat in ['pearson', 'spearman', 'rel_pearson', 'rel_spearman']:
                    for tag in ['all', 'no_first']:
                        x = [rep[f'k{k}'][f'{stat}_{tag}'] for rep in v['c7']]
                        put(f'C7v {stat} ({tag}, k={k})', ds, np.mean(x), np.std(x, ddof=1))
            if v['c6_full']:
                f = v['c6_full']
                g = [np.log(x['sigma_c'] / x['sigma_c_mostpop']) for x in f]
                put('C6-gain (full spectrum)', ds, np.mean(g), np.std(g, ddof=1))
                put('C6 sigma_c (full spectrum)', ds, np.mean([x['sigma_c'] for x in f]))
                put('C6 sigma_c uncorrected (full spectrum)', ds, np.mean([x['sigma_c_uncorrected'] for x in f]))
        e = json.load(open(f'results/exp3/{ds}.json'))['levels']
        for nm, key, sdk in [('C8 d_spec', 'd_spec', 'sd_d_spec'), ('C8 d_spec_rel', 'd_spec_rel', 'sd_d_spec_rel'),
                             ('C8 d_spec_norm', 'd_spec_norm', 'sd_d_spec_norm')]:
            put(nm, ds, e['0'][key] - e['1'][key], np.hypot(e['0'][sdk], e['1'][sdk]))
            put(nm + ' [null q=0.5]', ds, e['0'][key] - e['0.5'][key], np.hypot(e['0'][sdk], e['0.5'][sdk]))
        put('retained share at q=1', ds, e['1']['retained_share'])
    return pd.DataFrame(vals), pd.DataFrame(sds)


def cell(r):
    return f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '') + \
           (f" n={r['n']}" if r['n'] != 20 else '')


def main():
    V, SD = candidates()
    ds = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0)
    base = ds[[A.PRIMARY] + list(COV)]
    print('EXPERIMENT 4, PHASE 1 (exploratory), 20 main datasets. Spearman [95% CI]; * = CI excludes 0.\n')
    rows = []
    for c in [c for c in V if c != 'retained share at q=1' and '[null q=0.5]' not in c]:
        x = base.join(V[c].rename('x'))
        row = dict(candidate=c, target=cell(A.corr(x, 'x', A.PRIMARY)[0]),
                   partial_gini=cell(A.corr(x, 'x', A.PRIMARY, ['gini_item_pop'])[0]))
        for k, lab in COV.items():
            row[lab] = f"{A.corr(x, 'x', k)[0]['rho']:+.2f}"
        between = V[c].std(ddof=1)
        row['perturb_SD/between_SD'] = round(SD[c].median() / between, 3) if between > 0 and SD[c].notna().any() else np.nan
        rows.append(row)
    T = pd.DataFrame(rows)
    print(T.to_markdown(index=False))
    print('\nC8 and variants: further analyses (C8 was added after its Phase 1 values had been seen)\n')
    keep = V['retained share at q=1'] <= 0.15
    rows = []
    for c in ['C8 d_spec', 'C8 d_spec_rel', 'C8 d_spec_norm']:
        x = base.join(V[c].rename('x')).join(V[c + ' [null q=0.5]'].rename('x05'))
        loo = [spearmanr(x.drop(d).x, x.drop(d)[A.PRIMARY])[0] for d in x.index]
        rows.append(dict(candidate=c, target=cell(A.corr(x, 'x', A.PRIMARY)[0]),
                         partial_gini=cell(A.corr(x, 'x', A.PRIMARY, ['gini_item_pop'])[0]),
                         partial_sparsity=cell(A.corr(x, 'x', A.PRIMARY, ['sparsity'])[0]),
                         partial_both=cell(A.corr(x, 'x', A.PRIMARY, ['gini_item_pop', 'sparsity'])[0]),
                         loo_range=f'{min(loo):+.2f} to {max(loo):+.2f}',
                         null_q05_target=cell(A.corr(x, 'x05', A.PRIMARY)[0]),
                         null_q05_partial_gini=cell(A.corr(x, 'x05', A.PRIMARY, ['gini_item_pop'])[0]),
                         retain_le_15pct=cell(A.corr(x[keep], 'x', A.PRIMARY)[0]),
                         retain_le_15pct_partial_gini=cell(A.corr(x[keep], 'x', A.PRIMARY, ['gini_item_pop'])[0])))
    print(pd.DataFrame(rows).to_markdown(index=False))
    print(f"\nDatasets retaining more than 15% at q = 1 (excluded above): "
          f"{', '.join(f'{d} ({v:.2f})' for d, v in V['retained share at q=1'][~keep].items())}")
    print('\nValues per dataset:\n')
    print(V.round(4).to_markdown())
    V.to_csv('results/exp4/phase1_values.csv')
    T.to_csv('results/exp4/phase1_table.csv', index=False)


if __name__ == '__main__':
    main()
