"""
Pilot report for Experiment 2 with the pinned evaluation (test = latest interaction,
validation = second latest; random hold-out on datasets without timestamps).

Reads results/baselines/runs/*.csv and results/baselines/reference_points.csv and prints
and writes (results/baselines/pilot/):
  1. per dataset: hold-out, size, full-data NDCG@10 of each algorithm beside the
     random and most-popular references;
  2. median NDCG@10 RPA by strategy and rate, 95% bootstrap CI over datasets, for the
     timestamped group, the random-hold-out group and pooled (algorithms EASE and BPR,
     training seed 42; Pop and BPR@43 are not pooled);
  3. SC-Low minus each strategy, paired by dataset x algorithm x rate: median, CI over
     datasets, win rate;
  4. noise floor: spread of RPA across the three Random sampling seeds, and between BPR
     training seeds 42 and 43 for the same strategy and rate.
RPA = 100 * (NDCG@10 - NDCG@10 at 100%) / NDCG@10 at 100%, per dataset and algorithm.
"""

import glob
import os

import numpy as np
import pandas as pd

from run_baselines import boot_ci_median, SC_LOW

OUT = 'results/baselines/pilot/'
MAIN_ALGS = ['EASE', 'BPR']
RANDOMS = ['random', 'random_s43', 'random_s44']
NAMES = {'difficult_inverse': 'SC-Low', 'difficult': 'SC-High', 'random': 'Random',
         'random_s43': 'Random (seed 43)', 'random_s44': 'Random (seed 44)', 'temporal': 'Temporal',
         'popularity_head': 'Pop-head', 'popularity_tail': 'Pop-tail', 'degree': 'Degree',
         'item_similarity': 'Item-sim', 'svd_residual': 'SVD-resid', 'loss_pruning': 'Loss (BPR)',
         'tce_selection': 'T-CE select'}
GROUPS = [('timestamped', lambda d: d.holdout_mode == 'temporal'),
          ('random hold-out', lambda d: d.holdout_mode == 'random'),
          ('pooled', lambda d: d.holdout_mode.notna())]


def load():
    d = pd.concat([pd.read_csv(f) for f in glob.glob('results/baselines/runs/*.csv')], ignore_index=True)
    d = d[d.status == 'success'].copy()
    full = d[d.sampling_rate == 100].groupby(['dataset', 'algorithm']).ndcg.first().rename('ndcg_full')
    d = d.join(full, on=['dataset', 'algorithm'])
    d['rpa'] = 100 * (d.ndcg - d.ndcg_full) / d.ndcg_full.where(d.ndcg_full > 0)
    return d


def fmt(m, lo, hi):
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(42)
    d = load()
    ref = pd.read_csv('results/baselines/reference_points.csv').set_index('dataset')
    pd.set_option('display.width', 250)

    # 1. per-dataset references and full-data NDCG@10
    full = d[d.sampling_rate == 100].groupby(['dataset', 'algorithm']).ndcg.first().unstack()
    t1 = ref.loc[full.index, ['holdout_mode', 'explicit', 'users', 'catalog_items', 'interactions_per_user',
                              'density', 'ndcg10_random', 'ndcg10_most_pop']].join(full)
    t1.to_csv(OUT + 'full_data_vs_references.csv')
    print('1. Full-data NDCG@10 beside the references\n' + t1.round(4).to_string() + '\n')

    sub = d[(d.sampling_rate < 100) & d.algorithm.isin(MAIN_ALGS)]

    # 2. median RPA by strategy and rate
    rows = []
    for gname, gsel in GROUPS:
        g = sub[gsel(sub)]
        for (s, r), x in g.groupby(['strategy', 'sampling_rate']):
            v = x.rpa.to_numpy(float)
            lo, hi = boot_ci_median(v, x.dataset.to_numpy(), rng)
            rows.append(dict(group=gname, strategy=s, rate=r, median=np.nanmedian(v), lo=lo, hi=hi,
                             n_datasets=x.dataset.nunique(), n=len(x)))
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT + 'median_rpa_by_rate.csv', index=False)
    for gname, _ in GROUPS:
        g = t2[t2.group == gname]
        w = g.assign(cell=[fmt(a, b, c) for a, b, c in zip(g['median'], g.lo, g.hi)]).pivot(
            index='strategy', columns='rate', values='cell')
        w.index = [NAMES.get(i, i) for i in w.index]
        print(f"2. Median NDCG@10 RPA (%) [95% CI over datasets], {gname}, EASE + BPR, "
              f"{g.n_datasets.max()} datasets\n" + w.to_string() + '\n')

    # 3. SC-Low minus each strategy
    rows = []
    for gname, gsel in GROUPS:
        g = sub[gsel(sub)]
        wide = g.pivot_table(index=['dataset', 'algorithm', 'sampling_rate'], columns='strategy', values='rpa')
        for s in [c for c in wide.columns if c != SC_LOW]:
            pair = wide[[SC_LOW, s]].dropna()
            diff = (pair[SC_LOW] - pair[s]).to_numpy()
            lo, hi = boot_ci_median(diff, pair.index.get_level_values('dataset').to_numpy(), rng)
            rows.append(dict(group=gname, versus=NAMES.get(s, s), median_diff=np.median(diff), lo=lo, hi=hi,
                             win_rate=(diff > 0).mean(), n_pairs=len(pair),
                             n_datasets=pair.index.get_level_values('dataset').nunique()))
    t3 = pd.DataFrame(rows)
    t3.to_csv(OUT + 'sc_low_vs_strategies.csv', index=False)
    for gname, _ in GROUPS:
        g = t3[t3.group == gname].drop(columns='group')
        print(f"3. SC-Low minus strategy (NDCG@10 RPA, rates 10-90 pooled; positive = SC-Low better), {gname}\n"
              + g.round(3).to_string(index=False) + '\n')

    # 4. noise floor
    r = sub[sub.strategy.isin(RANDOMS)].pivot_table(
        index=['dataset', 'algorithm', 'sampling_rate'], columns='strategy', values='rpa')
    spread = (r.max(axis=1) - r.min(axis=1)).rename('range')
    sd = r.std(axis=1).rename('sd')
    nf = pd.concat([spread, sd], axis=1).reset_index()
    nf.to_csv(OUT + 'noise_random_seeds.csv', index=False)
    print('4a. Random strategy, 3 sampling seeds: range and SD of NDCG@10 RPA (percentage points) '
          'per dataset x algorithm x rate\n'
          + nf.groupby('sampling_rate')[['range', 'sd']].median().round(2).rename(
              columns={'range': 'median range', 'sd': 'median SD'}).to_string() + '\n'
          + 'overall median range %.2f, 90th percentile %.2f\n' % (nf['range'].median(), nf['range'].quantile(0.9)))

    b = d[(d.sampling_rate < 100) & d.algorithm.isin(['BPR', 'BPR@43'])].pivot_table(
        index=['dataset', 'strategy', 'sampling_rate'], columns='algorithm', values='rpa').dropna()
    if len(b):
        diff = (b['BPR'] - b['BPR@43']).abs()
        fb = d[(d.sampling_rate == 100) & d.algorithm.isin(['BPR', 'BPR@43'])].pivot_table(
            index='dataset', columns='algorithm', values='ndcg')
        diff.rename('abs_diff').reset_index().to_csv(OUT + 'noise_bpr_training_seeds.csv', index=False)
        print('4b. BPR training seeds 42 vs 43: |RPA difference| (percentage points) for the same strategy '
              'and rate\n' + diff.groupby(level='sampling_rate').median().round(2).rename('median').to_string()
              + '\noverall median %.2f, 90th percentile %.2f\n' % (diff.median(), diff.quantile(0.9))
              + 'full-data NDCG@10, seed 42 vs 43:\n' + fb.round(4).to_string() + '\n')


if __name__ == '__main__':
    main()
