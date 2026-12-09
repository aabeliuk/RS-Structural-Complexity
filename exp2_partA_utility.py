"""
Experiment 2, Part A denoising utility (EXP2_DESIGN.md, pre-specified secondary).
Noisy training data (r = 0.2 popularity noise); removal of the 20% highest-scored interactions per user
(at least 2 kept). Metrics on the fixed clean test set, relative to the noisy condition:
(metric(condition) - metric(noisy)) / metric(noisy), for NDCG and Recall at 10 and 20. Clean = the
main-study run of the seed-0 instance (reused). Share of injected interactions each rule removed.
  H5 (EASE): removal by SC gives higher NDCG@10 than random removal (paired over datasets, random averaged
  over its 3 seeds, bootstrap 95% CI of the mean difference above 0).
  python exp2_partA_utility.py <model>
"""
import glob
import json
import sys

import numpy as np
import pandas as pd

B = 2000
MET = ['ndcg@10', 'recall@10', 'ndcg@20', 'recall@20']


def boot(v):
    v = np.asarray(v, float)
    m = v[np.random.RandomState(0).randint(0, len(v), size=(B, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main(model):
    r = pd.DataFrame([json.load(open(f)) for f in glob.glob(f'results/exp2/runs/*__A_*__{model}.json')])
    assert (r.status == 'success').all()
    r['rule'] = r.condition.str[2:]
    clean = pd.DataFrame([json.load(open(f)) for f in glob.glob(f'results/exp1_study/runs/*__b400k_s0__{model}.json')])
    clean['dataset'] = clean.instance.str.split('__').str[0]
    clean = clean[clean.dataset.isin(r.dataset.unique())].assign(rule='clean')
    d = pd.concat([r, clean], ignore_index=True)
    rules = [x for x in ['clean', 'noisy', 'SC', 'SVDho', 'Sim', 'CE', 'Random_s0', 'Random_s1', 'Random_s2'] if x in set(d.rule)]
    print(f'EXPERIMENT 2, PART A UTILITY: {model}; {d.dataset.nunique()} datasets; r = 0.2 popularity noise; '
          f'remove 20% per user. Relative change vs the noisy condition (mean over datasets, bootstrap 95% CI).\n')
    rows = []
    noisy = d[d.rule == 'noisy'].set_index('dataset')
    for rule in rules:
        x = d[d.rule == rule].set_index('dataset')
        row = dict(rule=rule)
        for m in MET:
            rel = (x[f'test_{m}'] - noisy[f'test_{m}']) / noisy[f'test_{m}']
            a, lo, hi = boot(rel.dropna())
            row[f'{m}_vs_noisy'] = f'{a:+.3f} [{lo:+.3f}, {hi:+.3f}]'
        if 'injected_removed_share' in x:
            row['injected_removed'] = round(x.injected_removed_share.mean(), 3)
        rows.append(row)
    print(pd.DataFrame(rows).to_markdown(index=False))
    rnd = d[d.rule.str.startswith('Random')].groupby('dataset')['test_ndcg@10'].mean()
    sc = d[d.rule == 'SC'].set_index('dataset')['test_ndcg@10']
    diff = (sc - rnd).dropna()
    a, lo, hi = boot(diff)
    lab = 'H5 (pre-specified)' if model == 'EASE' else 'H5 analogue (secondary, one random seed)'
    print(f'\n{lab}: NDCG@10(SC removal) - NDCG@10(random removal) = {a:+.5f} [{lo:+.5f}, {hi:+.5f}]; '
          f'CI above 0: {lo > 0}; SC better on {(diff > 0).sum()} of {len(diff)} datasets')
    for other in ['SVDho', 'Sim', 'CE']:
        o = d[d.rule == other].set_index('dataset')['test_ndcg@10']
        if len(o):
            dd = (sc - o).dropna()
            a, lo, hi = boot(dd)
            print(f'  SC - {other}: {a:+.5f} [{lo:+.5f}, {hi:+.5f}], SC better on {(dd > 0).sum()} of {len(dd)}')
    gap = (noisy['test_ndcg@10'] - d[d.rule == 'clean'].set_index('dataset')['test_ndcg@10']) / d[d.rule == 'clean'].set_index('dataset')['test_ndcg@10']
    a, lo, hi = boot(gap.dropna())
    print(f'\nNoise cost: NDCG@10 noisy vs clean {a:+.3f} [{lo:+.3f}, {hi:+.3f}]; share of that loss recovered by SC removal: '
          f'{((sc - noisy["test_ndcg@10"]) / (d[d.rule == "clean"].set_index("dataset")["test_ndcg@10"] - noisy["test_ndcg@10"])).median():.2f} (median over datasets)')
    w = d.pivot_table(index='dataset', columns='rule', values='test_ndcg@10')[rules]
    print('\nTest NDCG@10 per dataset:\n')
    print(w.round(4).to_markdown())
    w.to_csv(f'results/exp2/partA_utility_{model}.csv')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'EASE')
