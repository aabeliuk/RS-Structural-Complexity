"""
Experiment 1 study, robustness arm 2 (metric stability, no training, no performance):
Spearman correlation of the dataset ranking of every predictor and baseline between
sample sizes (200k vs 400k; 400k vs full and 200k vs full on the arm 1 datasets).
One value per dataset and size (mean over seeds); excluded datasets left out.
Also writes the per-dataset size table of step 1.
Outputs: results/exp1_study/{arm2_stability.csv, size_table.csv}
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = 'results/exp1_study/'
METRICS = {'sc_rmse_norm_binary': 'RMSE_SC normalised (binary)', 'd_spec_binary': 'd_spec (binary)',
           'sc_rmse_raw_binary': 'RMSE_SC raw (binary)', 'svd_rmse_binary': 'SVD RMSE (binary)',
           'sc_rmse_norm_ratings': 'RMSE_SC normalised (ratings)', 'd_spec_ratings': 'd_spec (ratings)',
           'sparsity': 'sparsity', 'effective_rank_k50': 'effective rank', 'mean_inter_per_user': 'interactions/user',
           'gini_item_pop': 'popularity Gini', 'entropy_item_pop': 'popularity entropy (norm.)',
           'items': 'n_items', 'users': 'n_users'}


def main():
    inst = pd.read_csv(OUT + 'instances.csv')
    sizes = pd.read_csv(OUT + 'sizes.csv')
    study = inst[inst.arm == 'study']
    excluded = set(study[study.excluded].dataset)
    # size table
    st = study.groupby('dataset').agg(instances=('instance', 'count'), users_sampled=('users_sampled', 'mean'),
                                      final_users=('users', 'mean'), items=('items', 'mean'), rows=('rows', 'mean'),
                                      inter_per_user=('inter_per_user', 'mean'), used_in_full=('used_in_full', 'any'),
                                      excluded=('excluded', 'any'))
    st = sizes.set_index('dataset')[['raw_rows_dedup', 'raw_users', 'raw_items', 'core_rows', 'core_users', 'core_items',
                                     'has_timestamp', 'has_ratings', 'arm1']].join(st)
    st.to_csv(OUT + 'size_table.csv')
    # stability
    keep = inst[~inst.dataset.isin(excluded)].copy()
    keep['size'] = keep.arm.map({'study': '400k', 'arm2': '200k', 'arm1': 'full'})
    per = keep.groupby(['dataset', 'size'])[[m for m in METRICS if m in keep]].mean()
    rows = []
    for m in [m for m in METRICS if m in keep]:
        w = per[m].unstack('size')
        for a, b in [('200k', '400k'), ('400k', 'full'), ('200k', 'full')]:
            if a in w and b in w:
                d = w[[a, b]].dropna()
                if len(d) >= 4:
                    r, p = spearmanr(d[a], d[b])
                    rows.append(dict(metric=METRICS[m], sizes=f'{a} vs {b}', n=len(d), spearman=r, p=p))
    res = pd.DataFrame(rows)
    res.to_csv(OUT + 'arm2_stability.csv', index=False)
    pd.set_option('display.width', 250)
    print(st.to_string())
    print(res.pivot(index='metric', columns='sizes', values='spearman').round(3).to_string())
    print(res.groupby('sizes').n.max().to_string())


if __name__ == '__main__':
    main()
