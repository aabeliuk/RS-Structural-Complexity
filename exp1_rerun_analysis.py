"""
Analysis of the Experiment 1 rerun (results/exp1_rerun/). One point per dataset (mean of
its instances; the six identical-sample datasets have one instance).

Performance
  per model: P/NDCG/MRR/R@10 on test
  best-of:   per instance, the model with the highest validation NDCG@10, its test values
             for all four metrics; only models that completed on every instance count
  most-pop:  exact most-popular ranking (reference row)
Metrics (x): RMSE_SC binary raw / normalised, d_spec binary, and the same for the ratings
  variant (datasets with ratings only); baselines SVD RMSE (binary), sparsity, effective
  rank, mean interactions per user, item-popularity Gini and entropy.
Statistics (exp1_statistics.py functions): Spearman over datasets, 95% bootstrap CI over
  datasets (2,000 resamples), Holm within each table, |rho| difference of each of our
  metrics against each baseline (paired bootstrap), partial Spearman controlling for mean
  interactions per user, and for that plus sparsity.
Subsets: all datasets; without the datasets below the 100k budget; without the two below 10k.
Outputs: results/exp1_rerun/analysis/*.csv, report.txt; plots/exp1_rerun_figure1_*.{png,pdf}
"""

import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from exp1_rerun import BELOW_10K, BELOW_BUDGET
from exp1_statistics import holm, spearman

OUT = 'results/exp1_rerun/analysis/'
TARGETS = {'precision': 'P@10', 'ndcg': 'NDCG@10', 'mrr': 'MRR@10', 'recall': 'R@10'}
OURS = {'sc_rmse_raw_binary': 'RMSE_SC raw (binary)', 'sc_rmse_norm_binary': 'RMSE_SC norm (binary)',
        'd_spec_binary': 'd_spec (binary)', 'sc_rmse_raw_ratings': 'RMSE_SC raw (ratings)',
        'sc_rmse_norm_ratings': 'RMSE_SC norm (ratings)', 'd_spec_ratings': 'd_spec (ratings)'}
BASELINES = {'svd_rmse_binary': 'SVD RMSE (binary)', 'sparsity': 'sparsity', 'effective_rank_k50': 'eff. rank',
             'mean_inter_per_user': 'mean inter/user', 'gini_item_pop': 'pop. Gini', 'entropy_item_pop': 'pop. entropy'}
PAPER = {('RMSE_SC', 'P@10'): -0.62, ('RMSE_SC', 'NDCG@10'): -0.46, ('RMSE_SC', 'MRR@10'): -0.59,
         ('RMSE_SC', 'R@10'): -0.43, ('d_spec', 'P@10'): 0.71, ('d_spec', 'NDCG@10'): 0.51,
         ('d_spec', 'MRR@10'): 0.58, ('d_spec', 'R@10'): 0.31}
SUBSETS = {'all': [], 'without below-budget': BELOW_BUDGET, 'without below-10k': BELOW_10K}
# Table 1 versions computed (the per-model coverage, epochs and most-popular comparison cover every model)
FIXED_MODELS = ['LightGCN', 'NeuMF', 'CDAE']


def _table_job(args):
    per_ds, label, seed = args
    return table(per_ds, label, np.random.default_rng(seed))
N_BOOT = 2000


def load():
    runs = pd.DataFrame([json.load(open(f)) for f in glob.glob('results/exp1_rerun/runs/*.json')])
    met = pd.read_csv('results/exp1_rerun/metrics.csv')
    return runs, met


def partial(x, y, Z):
    rx, ry = rankdata(x), rankdata(y)
    R = np.column_stack([np.ones(len(x))] + [rankdata(z) for z in Z.T])
    res = lambda a: a - R @ np.linalg.lstsq(R, a, rcond=None)[0]
    return np.corrcoef(res(rx), res(ry))[0, 1]


def table(per_ds, label, rng):
    xs = [c for c in list(OURS) + list(BASELINES) if c in per_ds and per_ds[c].notna().sum() >= 5]
    rows, vs, pr = [], [], []
    boot_idx = [rng.integers(0, len(per_ds), len(per_ds)) for _ in range(N_BOOT)]
    for x in xs:
        cols = list(dict.fromkeys([x] + list(TARGETS) + ['mean_inter_per_user', 'sparsity']))
        d = per_ds[cols].dropna()
        for t in TARGETS:
            r, p = spearmanr(d[x], d[t])
            ids = d.index
            draws = []
            for b in boot_idx:
                s = per_ds.iloc[b]
                s = s[s.index.isin(ids)]
                if len(s) > 3:
                    draws.append(spearman(s[x].values, s[t].values))
            lo, hi = np.nanpercentile(draws, [2.5, 97.5])
            rows.append(dict(version=label, metric=OURS.get(x, BASELINES.get(x)), target=TARGETS[t], n=len(d),
                             rho=r, p=p, ci_low=lo, ci_high=hi))
            if x in OURS:
                for cname, zs in [('mean inter/user', ['mean_inter_per_user']),
                                  ('mean inter/user + sparsity', ['mean_inter_per_user', 'sparsity'])]:
                    point = partial(d[x].values, d[t].values, d[zs].values)
                    pd_draws = []
                    for b in boot_idx[:N_BOOT]:
                        s = d.iloc[rng.integers(0, len(d), len(d))]
                        if all(s[c].nunique() > 2 for c in [x, t] + zs):
                            pd_draws.append(partial(s[x].values, s[t].values, s[zs].values))
                    plo, phi = np.nanpercentile(pd_draws, [2.5, 97.5])
                    pr.append(dict(version=label, metric=OURS[x], target=TARGETS[t], control=cname, n=len(d),
                                   rho=r, partial_rho=point, ci_low=plo, ci_high=phi))
    corr = pd.DataFrame(rows)
    corr['p_holm'] = holm(corr.p)
    for o in [c for c in OURS if c in xs]:
        for bsl in [c for c in BASELINES if c in xs]:
            d = per_ds[[o, bsl] + list(TARGETS)].dropna()
            for t in TARGETS:
                point = abs(spearman(d[o].values, d[t].values)) - abs(spearman(d[bsl].values, d[t].values))
                draws = []
                for _ in range(N_BOOT):
                    s = d.iloc[rng.integers(0, len(d), len(d))]
                    draws.append(abs(spearman(s[o].values, s[t].values)) - abs(spearman(s[bsl].values, s[t].values)))
                lo, hi = np.nanpercentile(draws, [2.5, 97.5])
                vs.append(dict(version=label, ours=OURS[o], baseline=BASELINES[bsl], target=TARGETS[t], n=len(d),
                               diff_abs_rho=point, ci_low=lo, ci_high=hi))
    return corr, pd.DataFrame(vs), pd.DataFrame(pr)


def figure(per_ds, title, path):
    pairs = [('sc_rmse_raw_binary', 'RMSE_SC (binary, raw)'), ('d_spec_binary', 'd_spec (binary)')]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), dpi=200)
    for i, (x, xl) in enumerate(pairs):
        for j, (t, tl) in enumerate(TARGETS.items()):
            ax = axes[i, j]
            d = per_ds[[x, t]].dropna()
            ax.scatter(d[x], d[t], s=28, color='#2166ac', alpha=0.8, edgecolor='white', linewidth=0.5)
            r, p = spearmanr(d[x], d[t])
            ax.set_title(f"{tl} vs {xl}\nSpearman r = {r:.2f}, p = {p:.2g}", fontsize=11)
            ax.set_xlabel(xl)
            ax.set_ylabel(tl)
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
    rng = np.random.default_rng(42)
    pd.set_option('display.width', 250)
    runs, met = load()
    insts = sorted(met.instance)
    ok = runs[runs.status == 'success']
    # coverage and failures
    cov = runs.pivot_table(index='instance', columns='model', values='status',
                           aggfunc=lambda s: 'ok' if (s == 'success').all() else 'failed')
    cov = cov.reindex(insts)
    cov.to_csv(OUT + 'coverage.csv')
    complete = [m for m in cov.columns if (cov[m] == 'ok').all()]
    excluded = {m: list(cov.index[cov[m] != 'ok']) for m in cov.columns if m not in complete}
    lines = [f"instances: {len(insts)}; datasets: {met.dataset.nunique()}",
             f"models complete on every instance (best-of set): {complete}",
             f"excluded from best-of (instances where they failed or are missing): {excluded}"]
    # stopping epochs and times
    ep = ok.groupby('model').agg(best_epoch_median=('best_epoch', 'median'), epochs_run_median=('epochs_run', 'median'),
                                 epochs_run_max=('epochs_run', 'max'), hit_100=('epochs_run', lambda s: int((s >= 100).sum())),
                                 seconds_median=('seconds', 'median'), seconds_total_h=('seconds', lambda s: s.sum() / 3600),
                                 eval_check_max=('eval_check_max_diff', 'max'), n=('instance', 'count'))
    ep.to_csv(OUT + 'epochs_and_time.csv')
    lines.append('stopping epochs, time and evaluation-check deviation per model:\n' + ep.round(3).to_string())
    # performance per instance: best-of by validation NDCG@10 among complete models
    perf = ok[ok.model.isin(complete)]
    best = perf.loc[perf.groupby('instance').valid_ndcg10.idxmax()].set_index('instance')
    lines.append('best-of winners (instances): ' + best.model.value_counts().to_dict().__repr__())
    variants = {'best-of (validation)': best[list(TARGETS)]}
    for mdl in FIXED_MODELS:
        variants[f'fixed {mdl}'] = ok[ok.model == mdl].set_index('instance')[list(TARGETS)]
    # each model against the most-popular reference, per instance
    mp = met.set_index('instance')[[f'mostpop_{t}@10' for t in TARGETS]]
    vs_mp = ok.join(mp, on='instance')
    vs_mp['beats_mostpop_ndcg'] = vs_mp['ndcg'] > vs_mp['mostpop_ndcg@10']
    beat = vs_mp.groupby('model').agg(instances=('instance', 'count'), beats_mostpop=('beats_mostpop_ndcg', 'sum'),
                                      median_ndcg=('ndcg', 'median'), median_mostpop_ndcg=('mostpop_ndcg@10', 'median'))
    beat.to_csv(OUT + 'models_vs_mostpop.csv')
    lines.append('NDCG@10 against the most-popular reference, per model:\n' + beat.round(4).to_string())
    variants['most-popular reference'] = met.set_index('instance')[[f'mostpop_{t}@10' for t in TARGETS]].rename(
        columns={f'mostpop_{t}@10': t for t in TARGETS})
    xcols = [c for c in list(OURS) + list(BASELINES) if c in met]
    allc, allv, allp, jobs, figs = [], [], [], [], []
    for vname, P in variants.items():
        inst = met.set_index('instance')[['dataset'] + xcols].join(P, how='inner')
        per_ds_all = inst.groupby('dataset')[xcols + list(TARGETS)].mean()
        for sname, drop in SUBSETS.items():
            per_ds = per_ds_all[~per_ds_all.index.isin(drop)]
            jobs.append((per_ds, f'{vname} | {sname}', 42 + len(jobs)))
            figs.append((vname, sname, per_ds))
    from multiprocessing import Pool
    with Pool(8) as pool:
        for c, v, p in pool.map(_table_job, jobs):
            allc.append(c); allv.append(v); allp.append(p)
    for vname, sname, per_ds in figs:
        if True:
            if vname == 'best-of (validation)' or vname.startswith('fixed LightGCN'):
                tag = 'bestof' if vname.startswith('best') else 'LightGCN'
                figure(per_ds, f"Figure 1, rerun: {vname}, {sname}, one point per dataset, n = {len(per_ds)}",
                       f"plots/exp1_rerun_figure1_{tag}_{sname.replace(' ', '_')}")
    corr = pd.concat(allc); corr.to_csv(OUT + 'table1_all_versions.csv', index=False)
    pd.concat(allv).to_csv(OUT + 'ours_vs_baselines.csv', index=False)
    pd.concat(allp).to_csv(OUT + 'partial.csv', index=False)
    # Table 1 side by side with the paper (best-of, binary raw RMSE_SC and d_spec)
    key = {'RMSE_SC raw (binary)': 'RMSE_SC', 'd_spec (binary)': 'd_spec'}
    b = corr[corr.version.str.startswith('best-of') & corr.metric.isin(key)]
    side = b.assign(cell=[f"{r:+.2f} [{lo:+.2f},{hi:+.2f}]" for r, lo, hi in zip(b.rho, b.ci_low, b.ci_high)]
                    ).pivot_table(index=['metric', 'target'], columns='version', values='cell', aggfunc='first')
    side['paper (81 instances)'] = [PAPER.get((key[m], t)) for m, t in side.index]
    side.to_csv(OUT + 'table1_vs_paper.csv')
    lines.append('Table 1 (best-of, binary metrics) next to the paper:\n' + side.to_string())
    with open(OUT + 'report.txt', 'w') as f:
        f.write('\n\n'.join(lines) + '\n')
    print('\n\n'.join(lines))


if __name__ == '__main__':
    main()
