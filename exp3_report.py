"""
Experiment 3, Step 3 report (EXP3_DESIGN.md): H7 and H8 (and the same tests for the secondary predictors),
per-dataset predictor tables, sensitivity, and the exploratory null-corrected values.
H7/H8: per dataset, Spearman between q (6 levels) and the predictor; mean over the 20 datasets with
bootstrap 95% CI (2,000 resamples, seed 0); supported if the CI excludes zero. p: one-sample t test of
the per-dataset rhos (two-sided). Holm is over H7, H8 and H9 as designed: H9 needs the EASE fits; until
then the two p-values are also shown Holm-adjusted over the two available, labelled as interim.
Sensitivity: smallest q with |predictor(q) - predictor(0)| > 3 x its between-iteration SD at q = 0.
Exploratory (requested 2026-12-09): null-corrected value = predictor(q=0) - predictor(q=1) per dataset;
Spearman with the stored primary target, popularity Gini and sparsity (20 main datasets).
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

import exp1_study_analysis as A

DS = ['Amazon_Books', 'Amazon_Grocery_and_Gourmet_Food', 'Amazon_Movies_and_TV', 'BeerAdvocate', 'Behance',
      'DianPing', 'Food', 'GoodReads', 'RateBeer', 'RentTheRunway', 'Twitch-100k', 'anime', 'book-crossing',
      'lastfm', 'ml-1m', 'netflix', 'pinterest', 'steam', 'yahoo-music', 'yelp2022']
PRED = {'sc_rmse_norm': ('normalised RMSE_SC', +1, 'H7', 'sd_sc_rmse_norm_approx'),
        'd_spec': ('d_spec', -1, 'H8', 'sd_d_spec'),
        'svd_rmse': ('SVD RMSE', None, '', 'sd_svd_rmse'), 'sc_rmse_raw': ('raw RMSE_SC', None, '', 'sd_sc_rmse_raw'),
        'effective_rank': ('effective rank', None, '', None), 'd_spec_rel': ('d_spec_rel', None, '', 'sd_d_spec_rel'),
        'd_spec_norm': ('d_spec_norm', None, '', 'sd_d_spec_norm')}


def boot(v):
    v = np.asarray(v, float)
    m = v[np.random.RandomState(0).randint(0, len(v), size=(2000, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    rows = []
    for ds in DS:
        r = json.load(open(f'results/exp3/{ds}.json'))
        for q, v in r['levels'].items():
            rows.append(dict(dataset=ds, q=float(q), **{k: v[k] for k in v if not isinstance(v[k], (list, dict))}))
    d = pd.DataFrame(rows)
    inv = d[['users_counts_equal', 'item_counts_equal', 'no_duplicates', 'no_overlap_valid_test', 'same_rows_index',
             'item_popularity_ranking_equal']].all().to_dict()
    print('EXPERIMENT 3, STEP 3 (predictors only; no model fit yet).\n')
    print('Invariants over all 20 datasets x 6 levels:', inv)
    print('Most-popular test NDCG@10 identical to q = 0 in', int(d.mostpop_test_ndcg10_equal.sum()), 'of', len(d),
          'files (not an invariant: see EXP3_DEVIATIONS.md)\n')
    print('Share of original interactions retained (median over datasets [min, max]):')
    print(d.groupby('q').retained_share.agg(['median', 'min', 'max']).round(3).T.to_markdown(), '\n')
    res, p_primary = [], {}
    for k, (lab, sign, hyp, sdk) in PRED.items():
        rho = d.groupby('dataset').apply(lambda x: stats.spearmanr(x.q, x[k])[0])
        m, lo, hi = boot(rho)
        p = stats.ttest_1samp(rho, 0).pvalue
        row = dict(predictor=lab, test=hyp or 'secondary', predicted_sign={1: '+', -1: '-'}.get(sign, ''),
                   mean_rho_q=m, ci_lo=lo, ci_hi=hi, p=p, datasets_pos=int((rho > 0).sum()), datasets_neg=int((rho < 0).sum()),
                   ci_excludes_0=bool(lo > 0 or hi < 0))
        if hyp:
            p_primary[hyp] = p
        if sdk:
            def first_q(x):
                x = x.sort_values('q')
                base, sd = x[k].iloc[0], x[sdk].iloc[0]
                hit = x[(x[k] - base).abs() > 3 * sd]
                return hit.q.min() if len(hit) else np.nan
            fq = d.groupby('dataset').apply(first_q)
            row['sensitivity_median_q'] = fq.median()
            row['never_beyond_3sd'] = int(fq.isna().sum())
        res.append(row)
    res = pd.DataFrame(res)
    ps = np.array([p_primary['H7'], p_primary['H8']])
    o = np.argsort(ps); adj = np.empty(2); run = 0
    for rk, i in enumerate(o):
        run = max(run, min(1, (2 - rk) * ps[i])); adj[i] = run
    res.loc[res.test == 'H7', 'p_holm_interim_2'] = adj[0]
    res.loc[res.test == 'H8', 'p_holm_interim_2'] = adj[1]
    print('H7, H8 and the same test for the secondary predictors (per-dataset Spearman of predictor with q):\n')
    print(res.to_markdown(index=False, floatfmt='.4f'))
    print('\nPer-dataset values at each q:\n')
    for k, (lab, *_) in PRED.items():
        print(f'\n{lab}\n')
        print(d.pivot(index='dataset', columns='q', values=k).round(4).to_markdown())
    # exploratory: null-corrected values
    ds = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0)
    nc = d[d.q == 0].set_index('dataset')[list(PRED)] - d[d.q == 1].set_index('dataset')[list(PRED)]
    print('\nEXPLORATORY (requested 2026-12-09, not pre-specified): null-corrected value = predictor(q=0) - predictor(q=1), '
          '20 main datasets\n')
    out = []
    for k, (lab, *_) in PRED.items():
        x = ds[[A.PRIMARY, 'gini_item_pop', 'sparsity']].join(nc[k].rename('x'))
        cell = lambda r: f"{r['rho']:+.3f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')
        out.append(dict(predictor=lab, primary_target=cell(A.corr(x, 'x', A.PRIMARY)[0]),
                        gini=cell(A.corr(x, 'x', 'gini_item_pop')[0]), sparsity=cell(A.corr(x, 'x', 'sparsity')[0])))
    print(pd.DataFrame(out).to_markdown(index=False))
    print('\nNull-corrected values per dataset:\n')
    print(nc.round(4).to_markdown())
    d.to_csv('results/exp3/predictors_long.csv', index=False)
    res.to_csv('results/exp3/H7_H8.csv', index=False)
    nc.to_csv('results/exp3/null_corrected.csv')


if __name__ == '__main__':
    main()
