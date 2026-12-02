"""
Experiment 1 check from existing results only (no training; RS_Benchmark is read, never
modified). Outputs go to results/exp1_check/.

Inputs
  RS_Benchmark/results_100k/final_test_<dataset>_benchmark.csv   per model x sample
  RS_Benchmark/results_100k/aggregated_best_metrics_100k.csv     best per sample (paper)
Columns used as the paper's x-axis (Table 1 reproduces from them):
  RMSE_SC = rmse, d_spec = spectral_distance, SVD RMSE = rmse_svd,
  sparsity = sparsity, effective rank = effective_rank.

A  coverage: dataset x model, number of samples (0-3) with test results.
C  Table 1 in four versions (Spearman of each metric with P@10, NDCG@10, MRR@10, R@10):
   1 paper: 81 dataset-samples, best over the models that ran (must reproduce the paper)
   2 one point per dataset: mean of the 3 samples of metric and performance (n = 27)
   3 fixed model: one of the 3 models with the widest coverage, its own performance,
     one point per dataset (mean over the samples where it ran), datasets where it ran
   4 common set: best over a fixed set of >= 3 models, on the largest set of datasets
     where every model of the set ran on all 3 samples
   For 2-4: 95% bootstrap CI over datasets (2,000 resamples), Holm over the 20 tests of a
   version, ours-vs-baselines |rho| differences (paired bootstrap), and partial Spearman
   of RMSE_SC and d_spec controlling for sparsity. Functions from exp1_statistics.py.
D  wins: per model, datasets where it is best (NDCG@10, majority of samples) and
   datasets where it ran, overall and within regimes (see REGIMES).
E  Figure 1 for versions 2 and 3: 2 rows (RMSE_SC, d_spec) x 4 metrics, Spearman r, p.
"""

import glob
import itertools
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, fisher_exact

from exp1_statistics import holm, partial_spearman, spearman

OUT = 'results/exp1_check/'
SRC = 'RS_Benchmark/results_100k/'
METRICS = {'rmse': 'RMSE_SC', 'spectral_distance': 'd_spec', 'rmse_svd': 'SVD RMSE',
           'sparsity': 'sparsity', 'effective_rank': 'eff. rank'}
OURS = ['rmse', 'spectral_distance']
TARGETS = {'precision@10': 'P@10', 'ndcg@10': 'NDCG@10', 'mrr@10': 'MRR@10', 'recall@10': 'R@10'}
PAPER = {('rmse', t): v for t, v in zip(TARGETS, [-0.62, -0.46, -0.59, -0.43])}
PAPER.update({('spectral_distance', t): v for t, v in zip(TARGETS, [0.71, 0.51, 0.58, 0.31])})
N_BOOT = 2000
SEED = 42


def load_models():
    frames = []
    for f in sorted(glob.glob(SRC + 'final_test_*_benchmark.csv')):
        d = pd.read_csv(f)
        d.columns = d.columns.str.strip()
        d['dataset'] = os.path.basename(f).removeprefix('final_test_').removesuffix('_benchmark.csv')
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def dataset_level(per_ds, label, rng):
    """Spearman per metric x target over datasets, bootstrap CI, Holm, ours-vs-baselines, partial."""
    mets, tars = list(METRICS), list(TARGETS)
    X = per_ds[mets + tars].to_numpy(float)
    n = len(X)
    boot = np.full((N_BOOT, len(mets), len(tars)), np.nan)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        for i in range(len(mets)):
            for j in range(len(tars)):
                boot[b, i, j] = spearman(X[idx, i], X[idx, len(mets) + j])
    rows = []
    for i, m in enumerate(mets):
        for j, t in enumerate(tars):
            r, p = spearmanr(per_ds[m], per_ds[t])
            lo, hi = np.nanpercentile(boot[:, i, j], [2.5, 97.5])
            rows.append(dict(version=label, metric=METRICS[m], target=TARGETS[t], n=n, rho=r, p=p,
                             ci_low=lo, ci_high=hi))
    corr = pd.DataFrame(rows)
    corr['p_holm'] = holm(corr.p)
    vs = []
    for o in OURS:
        for bsl in [m for m in mets if m not in OURS]:
            for j, t in enumerate(tars):
                diff = np.abs(boot[:, mets.index(o), j]) - np.abs(boot[:, mets.index(bsl), j])
                point = abs(spearman(per_ds[o].values, per_ds[t].values)) - abs(
                    spearman(per_ds[bsl].values, per_ds[t].values))
                lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                vs.append(dict(version=label, ours=METRICS[o], baseline=METRICS[bsl], target=TARGETS[t],
                               diff_abs_rho=point, ci_low=lo, ci_high=hi))
    part = []
    for o in OURS:
        for t in tars:
            point = partial_spearman(per_ds[o].values, per_ds[t].values, per_ds['sparsity'].values)
            draws = []
            for _ in range(N_BOOT):
                s = rng.integers(0, n, n)
                sub = per_ds.iloc[s]
                if sub[o].nunique() > 2 and sub['sparsity'].nunique() > 2 and sub[t].nunique() > 2:
                    draws.append(partial_spearman(sub[o].values, sub[t].values, sub['sparsity'].values))
            lo, hi = np.nanpercentile(draws, [2.5, 97.5])
            part.append(dict(version=label, metric=METRICS[o], target=TARGETS[t], controlling_for='sparsity',
                             partial_rho=point, ci_low=lo, ci_high=hi, n=n))
    return corr, pd.DataFrame(vs), pd.DataFrame(part)


def figure(per_ds, title, path):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), dpi=200)
    for i, m in enumerate(OURS):
        for j, t in enumerate(TARGETS):
            ax = axes[i, j]
            ax.scatter(per_ds[m], per_ds[t], s=28, color='#2166ac', alpha=0.8, edgecolor='white', linewidth=0.5)
            r, p = spearmanr(per_ds[m], per_ds[t])
            ax.set_title(f"{TARGETS[t]} vs {METRICS[m]}\nSpearman r = {r:.2f}, p = {p:.2g}", fontsize=11)
            ax.set_xlabel(METRICS[m])
            ax.set_ylabel(TARGETS[t] if j == 0 or True else '')
            ax.grid(True, color='#e0e0e0', linewidth=0.5)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
    fig.suptitle(title, fontsize=13, fontweight='bold')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{path}.{ext}', bbox_inches='tight')
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pd.set_option('display.width', 250)
    d = load_models()
    agg = pd.read_csv(SRC + 'aggregated_best_metrics_100k.csv')
    struct = agg.set_index(['dataset', 'Sample'])[list(METRICS)]

    # ---- A. coverage
    cov = d.groupby(['dataset', 'Model']).Sample.nunique().unstack(fill_value=0)
    cov.to_csv(OUT + 'coverage_samples.csv')
    cov_summary = pd.DataFrame({'datasets_all_3_samples': (cov == 3).sum(), 'datasets_some': ((cov > 0) & (cov < 3)).sum(),
                                'datasets_none': (cov == 0).sum()}).sort_values('datasets_all_3_samples', ascending=False)
    cov_summary.to_csv(OUT + 'coverage_by_model.csv')
    print('A. Coverage (samples with test results, per dataset x model)\n' + cov.to_string() + '\n')
    print(cov_summary.to_string() + '\n')

    # ---- C1. as in the paper
    rows = []
    for m in METRICS:
        for t in TARGETS:
            r, p = spearmanr(agg[m], agg[t])
            rows.append(dict(version='1 paper (81 samples, best of models)', metric=METRICS[m], target=TARGETS[t],
                             n=len(agg), rho=r, p=p, paper=PAPER.get((m, t), np.nan)))
    v1 = pd.DataFrame(rows)
    mism = v1.dropna(subset=['paper'])
    mism = mism[(mism.rho.round(2) - mism.paper).abs() > 1e-9]
    if len(mism):
        print('VERSION 1 DOES NOT REPRODUCE THE PAPER:\n' + mism.to_string())
        v1.to_csv(OUT + 'table1_v1.csv', index=False)
        raise SystemExit(1)
    print('C1 reproduces the paper (RMSE_SC and d_spec rows, rounded to 2 decimals).')

    # ---- C2. one point per dataset
    per_ds2 = agg.groupby('dataset')[list(METRICS) + list(TARGETS)].mean()
    c2, vs2, pt2 = dataset_level(per_ds2, '2 per dataset (n=27, best of models)', rng)

    # ---- C3. fixed model, top-3 coverage
    top3 = list(cov_summary.index[:3])
    c3s, vs3s, pt3s, per_ds3 = [], [], [], {}
    for mdl in top3:
        x = d[d.Model == mdl].set_index(['dataset', 'Sample'])[list(TARGETS)].join(struct)
        p3 = x.groupby(level='dataset').mean()
        per_ds3[mdl] = p3
        c, v, pt = dataset_level(p3, f'3 fixed model {mdl} (n={len(p3)})', rng)
        c3s.append(c); vs3s.append(v); pt3s.append(pt)

    # ---- C4. common set of >= 3 models
    full = (cov == 3)
    best = None
    models = list(cov.columns)
    for k in range(3, len(models) + 1):
        for S in itertools.combinations(models, k):
            ds = full.index[full[list(S)].all(axis=1)]
            key = (len(ds), k)
            if best is None or key > best[0]:
                best = (key, S, list(ds))
    _, S4, ds4 = best
    x = d[d.Model.isin(S4) & d.dataset.isin(ds4)].groupby(['dataset', 'Sample'])[list(TARGETS)].max().join(struct)
    per_ds4 = x.groupby(level='dataset').mean()
    c4, vs4, pt4 = dataset_level(per_ds4, f'4 common set (n={len(per_ds4)})', rng)

    corr = pd.concat([v1.drop(columns='paper'), c2] + c3s + [c4], ignore_index=True)
    corr.to_csv(OUT + 'table1_versions.csv', index=False)
    pd.concat([vs2] + vs3s + [vs4]).to_csv(OUT + 'ours_vs_baselines.csv', index=False)
    pd.concat([pt2] + pt3s + [pt4]).to_csv(OUT + 'partial_controlling_sparsity.csv', index=False)
    with open(OUT + 'versions.txt', 'w') as f:
        f.write(f"version 3 models (widest coverage, all 3 samples): {top3}\n")
        for mdl in top3:
            f.write(f"  {mdl}: n = {len(per_ds3[mdl])} datasets: {list(per_ds3[mdl].index)}\n")
        f.write(f"version 4 common set: models {list(S4)}; {len(ds4)} datasets: {ds4}\n")
    print(open(OUT + 'versions.txt').read())

    # side-by-side Table 1
    corr['cell'] = [f"{r:+.2f}" + ('*' if p < 0.05 else '') for r, p in zip(corr.rho, corr.p)]
    wide = corr.pivot_table(index=['metric', 'target'], columns='version', values='cell', aggfunc='first')
    wide.to_csv(OUT + 'table1_side_by_side.csv')
    print('C. Table 1, four versions (Spearman rho; * p < 0.05 unadjusted)\n' + wide.to_string() + '\n')

    # ---- D. wins vs coverage
    win = d.loc[d.groupby(['dataset', 'Sample'])['ndcg@10'].idxmax(), ['dataset', 'Sample', 'Model']]
    win_ds = win.groupby('dataset').Model.agg(lambda s: s.value_counts().idxmax())
    ran_ds = (cov > 0)
    per = per_ds2.copy()
    regimes = {f'{METRICS[m]} above median': per[m] > per[m].median() for m in OURS}
    regimes.update({f'{METRICS[m]} at or below median': per[m] <= per[m].median() for m in OURS})
    rows = []
    for mdl in models:
        ran = ran_ds[mdl]
        wins = win_ds == mdl
        for rname, inreg in [('all datasets', pd.Series(True, index=per.index))] + list(regimes.items()):
            inreg = inreg.reindex(ran.index).fillna(False)
            a_ = int((wins & inreg).sum()); b_ = int((~wins & inreg & ran).sum())
            c_ = int((wins & ~inreg).sum()); d_ = int((~wins & ~inreg & ran).sum())
            row = dict(model=mdl, regime=rname, wins_in_regime=a_, datasets_in_regime=int(inreg.sum()),
                       ran_in_regime=int((ran & inreg).sum()), wins_outside=c_,
                       ran_outside=int((ran & ~inreg).sum()))
            if rname != 'all datasets':
                # odds ratio of winning in vs out of the regime, among datasets where the model ran
                tab = [[a_, b_], [c_, d_]]
                row['odds_ratio_ran_only'], row['fisher_p'] = fisher_exact(tab) if min(map(sum, tab)) > 0 else (np.nan, np.nan)
                # the same without restricting to datasets where it ran (all datasets count as losses)
                b_all = int((~wins & inreg).sum()); d_all = int((~wins & ~inreg).sum())
                row['odds_ratio_all_datasets'] = fisher_exact([[a_, b_all], [c_, d_all]])[0]
            rows.append(row)
    wins_tab = pd.DataFrame(rows)
    wins_tab.to_csv(OUT + 'wins_by_regime.csv', index=False)
    win_ds.rename('winner_ndcg10').to_csv(OUT + 'winner_per_dataset.csv')
    print('D. Wins (NDCG@10, majority of samples) vs datasets where the model ran\n'
          + wins_tab[wins_tab.regime == 'all datasets'].to_string(index=False) + '\n')

    # ---- E. figures
    figure(per_ds2, f'Figure 1, version 2: one point per dataset (mean of 3 samples), best of models, n = {len(per_ds2)}',
           'plots/exp1_check_figure1_v2')
    for mdl in top3:
        figure(per_ds3[mdl], f'Figure 1, version 3: fixed model {mdl}, one point per dataset, n = {len(per_ds3[mdl])}',
               f'plots/exp1_check_figure1_v3_{mdl}')
    print('wrote plots/exp1_check_figure1_v2.*, plots/exp1_check_figure1_v3_<model>.*')


if __name__ == '__main__':
    main()
