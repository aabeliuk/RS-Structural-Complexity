"""
Experiment 2 figure for one algorithm: OLD evaluation (stored results/<dataset>_<ALG>.csv)
against NEW evaluation (results/baselines/runs/<dataset>_<ALG>.csv: pinned test set and
catalog, latest-interaction / random hold-out, validation-based model selection).

Style follows create_publication_rpa_plots in plot_results.ipynb (colours, labels, fonts).
Four panels (Precision@10, NDCG@10, MRR@10, Recall@10); x = sampling rate; y = RPA as a
ratio, (metric - metric at 100%) / metric at 100%. Two rows: top = old, bottom = new.
Line = statistic over datasets (one value per dataset and rate), band = 95% bootstrap CI
of that statistic (1,000 resamples of datasets).

Same datasets in both rows: datasets with both old and new results. Temporal is not run
on random-hold-out datasets in the new evaluation, so in BOTH rows the Temporal line uses
only the latest-interaction datasets.
RPA reference at 100%: old = each strategy's own 100% row (as in the notebook);
new = the single full-data run.

"informative": the algorithm's full-data NDCG@10 (new evaluation) is at least 2x the
NDCG@10 of the most-popular ranking (results/baselines/reference_points.csv).

Usage: python exp2_replication.py EASE [--suffix _preview]
Outputs: plots/exp2_replication_<ALG>{suffix}{,_median}{,_informative}.{pdf,png},
         results/exp2_replication_<ALG>{suffix}.csv
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams

CORE = ['difficult', 'difficult_inverse', 'random', 'temporal']
# same styles and labels as plot_results.ipynb
STYLES = {
    'random': {'color': '#2166ac', 'linestyle': '-', 'label': 'Random'},
    'difficult': {'color': '#762a83', 'linestyle': '-', 'label': 'SC-RMSE High'},
    'difficult_inverse': {'color': '#5aae61', 'linestyle': '--', 'label': 'SC-RMSE Low'},
    'temporal': {'color': '#d6604d', 'linestyle': '-.', 'label': 'Temporal'},
}
METRICS = ['precision', 'ndcg', 'mrr', 'recall']
LABELS = ['Precision@10 (RPA)', 'NDCG@10 (RPA)', 'MRR@10 (RPA)', 'Recall@10 (RPA)']
N_BOOT = 1000


def style():
    rcParams.update({'font.family': 'serif', 'font.size': 12, 'axes.linewidth': 0.8, 'grid.linewidth': 0.5,
                     'lines.linewidth': 2.0, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
                     'savefig.facecolor': 'white'})


def load_old(alg):
    frames = []
    for f in glob.glob(f'results/*_{alg}.csv'):
        d = pd.read_csv(f)
        if {'strategy', 'sampling_rate', 'dataset'} <= set(d.columns) and set(d.strategy) <= set(CORE):
            frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d = d[d.get('status', 'success') == 'success'] if 'status' in d else d
    ref = d[d.sampling_rate == 100].groupby(['dataset', 'strategy'])[METRICS].mean()
    d = d[d.sampling_rate < 100].join(ref, on=['dataset', 'strategy'], rsuffix='_full')
    for m in METRICS:
        d[m + '_rpa'] = (d[m] - d[m + '_full']) / d[m + '_full'].where(d[m + '_full'] > 0)
    return d


def load_new(alg):
    d = pd.concat([pd.read_csv(f) for f in glob.glob(f'results/baselines/runs/*_{alg}.csv')], ignore_index=True)
    d = d[(d.status == 'success')]
    ref = d[d.sampling_rate == 100].groupby('dataset')[METRICS].first()
    holdout = d.groupby('dataset').holdout_mode.first()
    d = d[d.strategy.isin(CORE) & (d.sampling_rate < 100)].join(ref, on='dataset', rsuffix='_full')
    for m in METRICS:
        d[m + '_rpa'] = (d[m] - d[m + '_full']) / d[m + '_full'].where(d[m + '_full'] > 0)
    return d, ref, holdout


def boot(values, stat, rng):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    draws = [stat(rng.choice(values, len(values), replace=True)) for _ in range(N_BOOT)]
    return stat(values), *np.percentile(draws, [2.5, 97.5])


def summarise(d, datasets, temporal_datasets, stat, eval_name, subset):
    rng = np.random.default_rng(42)
    rows = []
    for s in CORE:
        ds_s = temporal_datasets if s == 'temporal' else datasets
        x = d[(d.strategy == s) & d.dataset.isin(ds_s)]
        for r, g in x.groupby('sampling_rate'):
            for m in METRICS:
                v, lo, hi = boot(g[m + '_rpa'], stat, rng)
                rows.append(dict(eval=eval_name, subset=subset, statistic=stat.__name__, strategy=STYLES[s]['label'],
                                 strategy_code=s, sampling_rate=r, metric=m, value=v, ci_low=lo, ci_high=hi,
                                 n_datasets=g.dataset.nunique()))
    return pd.DataFrame(rows)


def draw(summary, title_rows, path, title, footnote):
    style()
    fig, axes = plt.subplots(2, 4, figsize=(20, 11), dpi=300, sharey='row')
    for i, (ev, row_title) in enumerate(title_rows):
        for j, (m, lab) in enumerate(zip(METRICS, LABELS)):
            ax = axes[i, j]
            for s in ['difficult', 'difficult_inverse', 'random', 'temporal']:
                g = summary[(summary['eval'] == ev) & (summary.strategy_code == s) & (summary.metric == m)
                            ].sort_values('sampling_rate')
                if not len(g):
                    continue
                st = STYLES[s]
                low = s == 'difficult_inverse'
                ax.fill_between(g.sampling_rate, g.ci_low, g.ci_high, color=st['color'], alpha=0.18, linewidth=0, zorder=1)
                ax.plot(g.sampling_rate, g.value, color=st['color'], linestyle=st['linestyle'],
                        linewidth=3.0 if low else 2.0, alpha=1.0 if low else 0.75, label=st['label'],
                        marker='o', markersize=4, zorder=4 if low else 3)
            ax.axhline(0, color='black', linewidth=1.0, alpha=0.6)
            ax.set_title(lab if i == 0 else '', fontsize=14, fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'{row_title}\nRPA', fontsize=13)
            ax.set_xlabel('Sampling Rate (%)', fontsize=13)
            ax.grid(True, color='#d0d0d0', linewidth=0.5, alpha=0.8)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.tick_params(labelsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.02), ncol=4, frameon=False, fontsize=12)
    fig.suptitle(title, fontsize=15, fontweight='bold', y=0.995)
    import textwrap
    fig.text(0.5, -0.03, '\n'.join(textwrap.wrap(footnote, 170)), ha='center', va='top', fontsize=10)
    plt.subplots_adjust(wspace=0.15, hspace=0.28, top=0.92, bottom=0.12)
    for ext in ('png', 'pdf'):
        plt.savefig(f'{path}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('algorithm')
    ap.add_argument('--suffix', default='')
    args = ap.parse_args()
    alg = args.algorithm
    old = load_old(alg)
    new, full_new, holdout = load_new(alg)
    datasets = sorted(set(old.dataset) & set(new.dataset))
    # RPA is undefined when the new full-data run scores 0 on a metric: leave such datasets
    # out of BOTH rows so that the rows stay comparable
    zero_full = sorted(x for x in datasets if (full_new.loc[x, METRICS] <= 0).any())
    datasets = [x for x in datasets if x not in zero_full]
    print(f"  excluded (new full-data metric = 0, RPA undefined): {zero_full}")
    temporal_ds = [x for x in datasets if holdout.get(x) == 'temporal']
    ref = pd.read_csv('results/baselines/reference_points.csv').set_index('dataset')
    ratio = (full_new['ndcg'] / ref['ndcg10_most_pop']).reindex(datasets)
    informative = [x for x in datasets if ratio.get(x, 0) >= 2]

    print(f"{alg}: {len(datasets)} datasets in both rows: {datasets}")
    print(f"  latest-interaction hold-out ({len(temporal_ds)}): {temporal_ds}")
    print(f"  random hold-out: {[x for x in datasets if x not in temporal_ds]}")
    print(f"  informative ({len(informative)}; full-data NDCG@10 >= 2x most-popular): {informative}")
    print('  full-data NDCG@10 / most-popular NDCG@10: ' + ', '.join(f'{k} {v:.2f}' for k, v in ratio.items()))

    parts = []
    for subset, ds in [('all', datasets), ('informative', informative)]:
        tds = [x for x in temporal_ds if x in ds]
        for stat in (np.mean, np.median):
            parts.append(summarise(old, ds, tds, stat, 'old', subset))
            parts.append(summarise(new, ds, tds, stat, 'new', subset))
    summary = pd.concat(parts, ignore_index=True)
    summary['datasets'] = summary.apply(lambda r: ';'.join(
        (temporal_ds if r.strategy_code == 'temporal' else datasets) if r.subset == 'all'
        else [x for x in (temporal_ds if r.strategy_code == 'temporal' else datasets) if x in informative]), axis=1)
    summary.to_csv(f'results/exp2_replication_{alg}{args.suffix}.csv', index=False)

    rows = [('old', f'OLD evaluation (stored)'), ('new', f'NEW evaluation')]
    for subset, tag in [('all', ''), ('informative', '_informative')]:
        if subset == 'informative' and not informative:
            continue
        for stat, stag in [('mean', ''), ('median', '_median')]:
            s = summary[(summary.subset == subset) & (summary.statistic == stat)]
            ds = datasets if subset == 'all' else informative
            tds = [x for x in temporal_ds if x in ds]
            title = (f"{alg}: RPA {stat} over datasets, 95% bootstrap CI of the {stat} "
                     f"({'all' if subset == 'all' else 'informative'} datasets, n = {len(ds)}; same datasets in both rows)")
            foot = (f"SC-RMSE Low / High and Random: {', '.join(ds)}.  "
                    f"Excluded from both rows (new full-data value 0, RPA undefined): {', '.join(zero_full) or 'none'}.  "
                    f"Temporal (latest-interaction hold-out only, both rows): {', '.join(tds) if tds else 'none'}.  "
                    f"Top: stored results of the old evaluation.  Bottom: corrected evaluation "
                    f"(pinned test rows and catalog, latest-interaction / random hold-out, validation-based selection).  "
                    f"Rates in bottom row: {', '.join(str(int(r)) for r in sorted(new.sampling_rate.unique()))}%.")
            draw(s, rows, f'plots/exp2_replication_{alg}{args.suffix}{stag}{tag}', title, foot)
    new_tab = summary[(summary['eval'] == 'new') & (summary.metric == 'ndcg')]
    pd.set_option('display.width', 250)
    for subset in ['all', 'informative']:
        for stat in ['mean', 'median']:
            t = new_tab[(new_tab.subset == subset) & (new_tab.statistic == stat)]
            if len(t):
                w = t.assign(cell=[f"{v:+.3f} [{a:+.3f}, {b:+.3f}]" for v, a, b in zip(t.value, t.ci_low, t.ci_high)]
                             ).pivot(index='strategy', columns='sampling_rate', values='cell')
                print(f"\nNEW evaluation, NDCG@10 RPA (ratio), {stat} [95% bootstrap CI], {subset} datasets\n{w.to_string()}")


if __name__ == '__main__':
    main()
