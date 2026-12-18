"""EXPLORATORY (2026-12-18), from stored values (results/exp6/ext30/h12_30.csv, written by exp6x_h12_report.py).
1. Direction of the gain (400k vs 100k; 9-vs-9 and 15-vs-9) and sign agreement of delta-metric and delta-gain.
2. Spearman across datasets of SC_rank with the gain measured on the same samples: 100k (9 models) and 400k (9 models);
   datasets with an infinite metric excluded and listed. Bootstrap 95% CI (exp5.boot_rho, 2,000 resamples, seed 0)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import exp5

X = pd.read_csv('results/exp6/ext30/h12_30.csv', index_col=0)
sets = [('20 main', exp5.MAIN), ('10 added', exp5.ADDED), ('30 pooled', exp5.MAIN + exp5.ADDED)]
print('EXPLORATORY (not pre-specified), from stored values.\n\n1. Direction of the gain\n')
rows = []
for lab, ds in sets:
    x = X.loc[ds]
    rows.append({'set': lab, 'gain(400k) > gain(100k), 9 vs 9': f"{int((x.d_gain_9v9 > 0).sum())}/{len(x)}",
                 'gain(400k) > gain(100k), 15 vs 9': f"{int((x.d_gain_15v9 > 0).sum())}/{len(x)}",
                 'same sign d_metric and d_gain, 9 vs 9': f"{int((np.sign(x.d_metric) == np.sign(x.d_gain_9v9)).sum())}/{len(x)}",
                 'same sign d_metric and d_gain, 15 vs 9': f"{int((np.sign(x.d_metric) == np.sign(x.d_gain_15v9)).sum())}/{len(x)}"})
print(pd.DataFrame(rows).set_index('set').T.to_markdown())
neg = X[(X.d_gain_9v9 <= 0) | (X.d_gain_15v9 <= 0) | (X.d_metric <= 0)][['group', 'd_metric', 'd_gain_15v9', 'd_gain_9v9']]
print('\nDatasets with a non-positive delta:\n' + neg.round(3).to_markdown())
print('\n2. SC_rank vs gain on the same samples (9 models), Spearman [bootstrap 95% CI], one-sided p (greater)\n')
rows = []
for lab, ds in sets:
    x = X.loc[ds]
    row = {'set': lab}
    for side, m, g in [('100k', 'metric_100k', 'gain_100k'), ('400k', 'metric_400k', 'gain_400k_9')]:
        ok = x[np.isfinite(x[m])]
        r, p = spearmanr(ok[m], ok[g], alternative='greater')
        lo, hi = exp5.boot_rho(ok[m], ok[g])
        row[f'{side}: n'] = len(ok)
        row[f'{side}: rho'] = f'{r:+.3f} [{lo:+.2f}, {hi:+.2f}], p = {p:.3g}'
        row[f'{side}: excluded (infinite)'] = ', '.join(x.index[~np.isfinite(x[m])]) or 'none'
    rows.append(row)
print(pd.DataFrame(rows).set_index('set').T.to_markdown())
