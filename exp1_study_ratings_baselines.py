"""
Ratings versions of two baselines, for the datasets with ratings (main 20 -> 13 datasets).
SVD RMSE (ratings) was already stored (svd_rmse_ratings, from the ratings-variant run);
effective rank (ratings) is computed here with the same function and k = 50 as the binary one, on
the training matrix with the true ratings. Then both are added as rows to the correlation tables
by metric (three targets). Exploratory additions to the tables; no change to the primary tests.
"""
import pickle
from multiprocessing import Pool

import numpy as np
import pandas as pd

import exp1_rerun as E
import exp1_study as S
import exp1_study_analysis as A


def erank(i):
    tr = pickle.load(open(S.SPLITS + f'{i}.pkl', 'rb'))['train']
    R, _, _ = E.exp1.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=tr.rating.astype(float)))
    return i, float(E.exp1.effective_rank(R.astype('float32'), k=50))


if __name__ == '__main__':
    it = pd.read_csv(A.OUT + 'instance_table_main.csv')
    ins = list(it[it.has_ratings].instance)
    with Pool(8) as p:
        er = dict(p.map(erank, ins))
    it['effective_rank_k50_ratings'] = it.instance.map(er)
    # check: the binary value recomputed the same way equals the stored one (first instance)
    tr = pickle.load(open(S.SPLITS + f'{ins[0]}.pkl', 'rb'))['train']
    Rb, _, _ = E.exp1.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    print('binary effective rank recomputed vs stored:', float(E.exp1.effective_rank(Rb.astype('float32'), k=50)),
          it.set_index('instance').loc[ins[0], 'effective_rank_k50'])
    it[['instance', 'dataset', 'effective_rank_k50_ratings']].to_csv(A.OUT + 'ratings_baselines_instances_main.csv', index=False)
    ds = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0)
    g = it.groupby('dataset')
    ds['effective_rank_k50_ratings'] = g.effective_rank_k50_ratings.mean()
    ds['svd_rmse_ratings'] = g.svd_rmse_ratings.mean()
    for m, K in [(m, K) for K in (10, 20) for m in A.METRICS]:
        it[f'lbr_{m}@{K}'] = np.log(it[f'best_test_{m}@{K}'] / it[f'random_test_{m}@{K}'])
        ds[f'lbr_{m}@{K}'] = g[f'lbr_{m}@{K}'].mean()
        ds[f'raw_{m}@{K}'] = g[f'best_test_{m}@{K}'].mean()
    lab = lambda m, K: f"{dict(precision='P', recall='Recall', ndcg='NDCG', mrr='MRR')[m]}@{K}"
    targets = {'log(best / most-popular), primary target family': 'log_best_mp_{m}@{K}',
               'log(best / random)': 'lbr_{m}@{K}',
               'raw best score: EXPLORATORY, raw scores are not in the design': 'raw_{m}@{K}'}
    L = pd.read_csv(A.OUT + 'correlations_by_metric_main.csv')
    L = L[~L.variable.isin(['SVD RMSE (ratings)', 'effective rank (ratings)'])]
    new = []
    for title, pat in targets.items():
        for x, vl in [('svd_rmse_ratings', 'SVD RMSE (ratings)'), ('effective_rank_k50_ratings', 'effective rank (ratings)')]:
            for m, K in [(m, K) for K in (10, 20) for m in A.METRICS]:
                r, _ = A.corr(ds, x, pat.format(m=m, K=K))
                new.append(dict(target=title, metric=lab(m, K), variable=vl, n=r['n'], rho=r['rho'], ci_lo=r['lo'],
                                ci_hi=r['hi'], p=r['p']))
    L = pd.concat([L, pd.DataFrame(new)], ignore_index=True)
    L.to_csv(A.OUT + 'correlations_by_metric_main.csv', index=False)
    N = pd.DataFrame(new)
    N['cell'] = N.apply(lambda r: f"{r.rho:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]" + ('*' if r.ci_lo > 0 or r.ci_hi < 0 else ''), axis=1)
    for title in targets:
        print(f'\n### {title} (n = {N.n.iloc[0]})\n')
        print(N[N.target == title].pivot(index='variable', columns='metric', values='cell')[
            [lab(m, K) for K in (10, 20) for m in A.METRICS]].to_markdown())
    # binary rows for the same 13 datasets, for comparison
    print('\nBinary versions on the same 13 datasets, primary target NDCG@10:')
    sub = ds[ds.has_ratings]
    for x, vl in [('svd_rmse_binary', 'SVD RMSE (binary)'), ('effective_rank_k50', 'effective rank (binary)'),
                  ('svd_rmse_ratings', 'SVD RMSE (ratings)'), ('effective_rank_k50_ratings', 'effective rank (ratings)')]:
        r, _ = A.corr(sub, x, A.PRIMARY)
        print(f"  {vl}: {r['rho']:+.3f} [{r['lo']:+.2f}, {r['hi']:+.2f}] n={r['n']}")
