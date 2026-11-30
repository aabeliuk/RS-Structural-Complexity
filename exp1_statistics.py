"""
Statistics for Experiment 1 that respect the nesting of samples within datasets.

Experiment 1 correlates structural-complexity metrics with the best recommendation
performance over 81 dataset instances = 27 datasets x 3 subsamples. The three
subsamples of a dataset are not independent observations, so a Spearman test on
81 points overstates the evidence (pseudo-replication). This script reports the
same correlations in ways that treat the dataset as the unit of analysis.

Input: one CSV row per dataset instance, with
    - a dataset column (default: `dataset`)
    - complexity metrics, e.g. rmse_sc, d_spec, sparsity, effective_rank, rmse_svd
    - performance targets, e.g. precision@10, ndcg@10, mrr@10, recall@10
      (best over algorithms, as in the paper)

For every metric x target it reports
    rho_instances, p_instances   Spearman over all instances (what the paper reports now)
    rho_datasets,  p_datasets    Spearman over per-dataset means (n = number of datasets)
    ci_low, ci_high              95% bootstrap CI of rho_datasets
                                 (datasets resampled with replacement)
    p_holm                       Holm-adjusted p_datasets over all metric x target tests
Also
    ICC per variable             share of variance that lies between datasets
                                 (near 1 = the three samples are near-duplicates)
    ours vs baselines            bootstrap CI over datasets of |rho(ours)| - |rho(baseline)|
    complementarity              partial Spearman of each proposed metric with the target,
                                 controlling for the other one (dataset level)

Outputs (deterministic; seed fixed):
    results/exp1_stats_correlations.csv
    results/exp1_stats_icc.csv
    results/exp1_stats_vs_baselines.csv
    results/exp1_stats_complementarity.csv
    results/exp1_stats_table.tex

Usage:
    python exp1_statistics.py --input results/exp1_instances.csv
    python exp1_statistics.py --input X.csv --metrics rmse_sc d_spec sparsity \
        --targets "precision@10" "ndcg@10" --ours rmse_sc d_spec
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

SEED = 42
N_BOOT = 10000
KNOWN_METRICS = ['rmse_sc', 'd_spec', 'sparsity', 'effective_rank', 'rmse_svd']
KNOWN_TARGETS = ['precision@10', 'ndcg@10', 'mrr@10', 'recall@10']
OURS = ['rmse_sc', 'd_spec']


def spearman(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def icc1(values, groups):
    """One-way random-effects ICC(1): between-dataset share of the variance."""
    df = pd.DataFrame({'v': values, 'g': groups}).dropna()
    sizes = df.groupby('g').size()
    n_groups, n_total = len(sizes), len(df)
    if n_groups < 2 or n_total == n_groups:
        return np.nan
    grand = df.v.mean()
    means = df.groupby('g').v.transform('mean')
    msb = ((means - grand) ** 2).sum() / (n_groups - 1)
    msw = ((df.v - means) ** 2).sum() / (n_total - n_groups)
    k0 = (n_total - (sizes ** 2).sum() / n_total) / (n_groups - 1)
    return (msb - msw) / (msb + (k0 - 1) * msw)


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after removing the (rank-)linear effect of z."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return np.corrcoef(res(rx), res(ry))[0, 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True)
    ap.add_argument('--group', default='dataset')
    ap.add_argument('--metrics', nargs='*', default=None)
    ap.add_argument('--targets', nargs='*', default=None)
    ap.add_argument('--ours', nargs='*', default=OURS)
    ap.add_argument('--out-dir', default='results/')
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    lower = {c.lower(): c for c in df.columns}
    metrics = args.metrics or [lower[m] for m in KNOWN_METRICS if m in lower]
    targets = args.targets or [lower[t] for t in KNOWN_TARGETS if t in lower]
    ours = [m for m in args.ours if m in metrics]
    if not metrics or not targets:
        raise SystemExit(f'Pass --metrics and --targets. Columns found: {list(df.columns)}')
    df = df.dropna(subset=[args.group] + metrics + targets).reset_index(drop=True)
    groups = df[args.group].values
    per_ds = df.groupby(args.group)[metrics + targets].mean()
    sizes = df.groupby(args.group).size()
    print(f'{len(df)} instances, {len(per_ds)} datasets '
          f'(samples per dataset: min {sizes.min()}, max {sizes.max()})')
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # one set of bootstrap draws shared by every statistic, so differences are paired
    # the dataset is the resampling unit: bootstrap the per-dataset means
    X = per_ds[metrics + targets].to_numpy(float)
    col = {c: i for i, c in enumerate(metrics + targets)}
    boot = np.full((N_BOOT, len(metrics), len(targets)), np.nan)
    for b in range(N_BOOT):
        idx = rng.integers(0, len(X), len(X))
        R = np.apply_along_axis(rankdata, 0, X[idx])
        C = np.corrcoef(R, rowvar=False)
        boot[b] = C[np.ix_([col[m] for m in metrics], [col[t] for t in targets])]

    # ---- correlations
    rows = []
    for i, m in enumerate(metrics):
        for j, t in enumerate(targets):
            r_i, p_i = spearmanr(df[m], df[t])
            r_d, p_d = spearmanr(per_ds[m], per_ds[t])
            lo, hi = np.nanpercentile(boot[:, i, j], [2.5, 97.5])
            rows.append({'metric': m, 'target': t, 'n_instances': len(df), 'rho_instances': r_i,
                         'p_instances': p_i, 'n_datasets': len(per_ds), 'rho_datasets': r_d,
                         'p_datasets': p_d, 'ci_low': lo, 'ci_high': hi,
                         'ci_excludes_zero': bool(lo > 0 or hi < 0)})
    corr = pd.DataFrame(rows)
    corr['p_holm'] = holm(corr.p_datasets)
    corr.to_csv(os.path.join(args.out_dir, 'exp1_stats_correlations.csv'), index=False)

    # ---- ICC
    icc = pd.DataFrame([{'variable': v, 'icc': icc1(df[v].values, groups)} for v in metrics + targets])
    icc.to_csv(os.path.join(args.out_dir, 'exp1_stats_icc.csv'), index=False)

    # ---- ours vs baselines: |rho(ours)| - |rho(baseline)|, paired cluster bootstrap
    rows = []
    for o in ours:
        for bsl in [m for m in metrics if m not in ours]:
            for j, t in enumerate(targets):
                d = np.abs(boot[:, metrics.index(o), j]) - np.abs(boot[:, metrics.index(bsl), j])
                point = abs(spearman(per_ds[o], per_ds[t])) - abs(spearman(per_ds[bsl], per_ds[t]))
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                rows.append({'ours': o, 'baseline': bsl, 'target': t, 'diff_abs_rho': point,
                             'ci_low': lo, 'ci_high': hi, 'share_boot_ours_stronger': np.nanmean(d > 0)})
    vs = pd.DataFrame(rows)
    vs.to_csv(os.path.join(args.out_dir, 'exp1_stats_vs_baselines.csv'), index=False)

    # ---- complementarity of the two proposed metrics (dataset level)
    rows = []
    if len(ours) == 2:
        a, b = ours
        ds_groups = per_ds.index.to_numpy()
        for t in targets:
            for x, z in [(a, b), (b, a)]:
                point = partial_spearman(per_ds[x].values, per_ds[t].values, per_ds[z].values)
                draws = []
                for _ in range(2000):
                    s = rng.integers(0, len(ds_groups), len(ds_groups))
                    sub = per_ds.iloc[s]
                    if sub[x].nunique() > 2 and sub[z].nunique() > 2:
                        draws.append(partial_spearman(sub[x].values, sub[t].values, sub[z].values))
                lo, hi = np.nanpercentile(draws, [2.5, 97.5])
                rows.append({'metric': x, 'controlling_for': z, 'target': t,
                             'rho_datasets': spearman(per_ds[x].values, per_ds[t].values),
                             'partial_rho': point, 'ci_low': lo, 'ci_high': hi})
        rows.append({'metric': a, 'controlling_for': '(correlation with ' + b + ')', 'target': '-',
                     'rho_datasets': spearman(per_ds[a].values, per_ds[b].values)})
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(args.out_dir, 'exp1_stats_complementarity.csv'), index=False)

    # ---- LaTeX table: dataset-level rho with cluster-bootstrap CI
    def stars(p):
        return '^{***}' if p < 0.001 else '^{**}' if p < 0.01 else '^{*}' if p < 0.05 else ''
    lines = ['% Generated by exp1_statistics.py -- do not edit by hand',
             r'\begin{tabular}{l' + 'c' * len(targets) + '}', r'\toprule',
             'Metric & ' + ' & '.join(t.replace('_', r'\_') for t in targets) + r' \\', r'\midrule']
    for m in metrics:
        cells = []
        for t in targets:
            r = corr[(corr.metric == m) & (corr.target == t)].iloc[0]
            cells.append(f"${r.rho_datasets:.2f}{stars(r.p_holm)}$ {{\\scriptsize [{r.ci_low:.2f}, {r.ci_high:.2f}]}}")
        lines.append(m.replace('_', r'\_') + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    with open(os.path.join(args.out_dir, 'exp1_stats_table.tex'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    pd.set_option('display.width', 200)
    print('\nCorrelations (instances vs datasets):')
    print(corr[['metric', 'target', 'rho_instances', 'p_instances', 'rho_datasets', 'p_datasets',
                'p_holm', 'ci_low', 'ci_high']].round(4).to_string(index=False))
    print('\nICC (between-dataset share of variance):')
    print(icc.round(3).to_string(index=False))
    if len(vs):
        print('\nOurs vs baselines, dataset-level |rho| difference with 95% bootstrap CI:')
        print(vs.round(3).to_string(index=False))
    if len(comp):
        print('\nComplementarity (partial Spearman, dataset level):')
        print(comp.round(3).to_string(index=False))
    sig_i = (corr.p_instances < 0.05).sum()
    sig_d = (corr.p_holm < 0.05).sum()
    print(f'\n{sig_i}/{len(corr)} tests significant at 0.05 on instances; '
          f'{sig_d}/{len(corr)} on dataset means after Holm correction.')


if __name__ == '__main__':
    main()
