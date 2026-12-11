"""
Experiment 2, Figure 2 (redrawn, 2026-12-11): RPA = (NDCG@10 subset - NDCG@10 full) / NDCG@10 full on the
test set, EASE, against the per-user keep rate. Panel A: the four strategies of the paper's figure (SC-Low,
SC-High, Random [mean of 3 seeds], Temporal [14 datasets with timestamps]) at 10, 30, 50, 70, 90%. Panel B:
all Part B rules at 50, 70, 90%. Lines = mean over datasets, bands = bootstrap 95% CI (2,000, seed 0).
Second figure: one panel per dataset (four strategies).
Outputs: results/exp2/figure2.{png,pdf}, figure2_per_dataset.{png,pdf}, figure2_data.csv
"""
import glob
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RATES = [10, 30, 50, 70, 90]
COL = {'SC_low': '#257de0', 'SC_high': '#f47230', 'Random': '#666666', 'Temporal': '#008a17', 'SVDho_low': '#6a4ce2',
       'Sim': '#ee7fac', 'pop_head': '#f2a600', 'CE_low': '#00b894'}
LAB = {'SC_low': 'SC-Low', 'SC_high': 'SC-High', 'Random': 'Random (3 seeds)', 'Temporal': 'Temporal', 'SVDho_low': 'SVD-heldout low',
       'Sim': 'Item similarity', 'pop_head': 'Popularity head', 'CE_low': 'Low CE loss'}


def load():
    r = pd.DataFrame([json.load(open(f)) for f in glob.glob('results/exp2/runs/*__B_*__EASE.json')])
    assert (r.status == 'success').all()
    r['rate'] = r.condition.str.extract(r'_q(\d+)$')[0].astype(int)
    r['rule'] = r.condition.str.replace(r'^B_', '', regex=True).str.replace(r'_q\d+$', '', regex=True)
    full = {f.split('/')[-1].split('__')[0]: json.load(open(f))['test_ndcg@10'] for f in glob.glob('results/exp1_study/runs/*__b400k_s0__EASE.json')}
    r['rpa'] = (r['test_ndcg@10'] - r.dataset.map(full)) / r.dataset.map(full)
    r['rule'] = r.rule.where(~r.rule.str.startswith('Random'), 'Random')
    return r.groupby(['dataset', 'rule', 'rate'], as_index=False).rpa.mean()


def boot(v):
    v = np.asarray(v, float)
    m = v[np.random.RandomState(0).randint(0, len(v), size=(2000, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def summary(d):
    rows = []
    for (rule, rate), x in d.groupby(['rule', 'rate']):
        m, lo, hi = boot(x.rpa)
        rows.append(dict(rule=rule, rate=rate, n=len(x), mean=m, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def main():
    d = load()
    d.to_csv('results/exp2/figure2_data.csv', index=False)
    S = summary(d)
    plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.edgecolor': '#666666',
                         'xtick.color': '#666666', 'ytick.color': '#666666'})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, rules, rates, title in [(axes[0], ['SC_low', 'SC_high', 'Random', 'Temporal'], RATES, 'A. The four strategies, 10-90%'),
                                    (axes[1], ['SC_low', 'SC_high', 'Random', 'Temporal', 'SVDho_low', 'Sim', 'pop_head', 'CE_low'], [50, 70, 90],
                                     'B. All rules, 50-90%')]:
        ax.axhline(0, color='#999999', linewidth=0.8)
        ax.grid(True, color='#e5e5e5', linewidth=0.6)
        for rule in rules:
            s = S[(S.rule == rule) & S.rate.isin(rates)].sort_values('rate')
            ax.fill_between(s.rate, s.lo, s.hi, color=COL[rule], alpha=0.12, linewidth=0)
            ax.plot(s.rate, s['mean'], color=COL[rule], linewidth=2, marker='o', markersize=5,
                    label=LAB[rule] + (f' (n={s.n.iloc[0]})' if s.n.iloc[0] != 20 else ''))
        ax.set_xticks(rates)
        ax.set_xlabel('share of each user\'s training interactions kept (%)')
        ax.set_title(title, loc='left', fontsize=10)
        for sp_ in ('top', 'right'):
            ax.spines[sp_].set_visible(False)
        ax.legend(frameon=False, fontsize=7.5, loc='lower right')
    axes[0].set_ylabel('RPA of NDCG@10 vs full data (EASE)\nmean over datasets, 95% CI')
    fig.suptitle('Figure 2 (redrawn). Selection on clean data, 20 main datasets, seed-0 instance', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ('png', 'pdf'):
        fig.savefig(f'results/exp2/figure2.{ext}', dpi=200)
    ds = sorted(d.dataset.unique())
    fig, axes = plt.subplots(4, 5, figsize=(16, 12), sharex=True)
    for ax, name in zip(axes.ravel(), ds):
        ax.axhline(0, color='#999999', linewidth=0.7)
        for rule in ['SC_low', 'SC_high', 'Random', 'Temporal']:
            x = d[(d.dataset == name) & (d.rule == rule)].sort_values('rate')
            if len(x):
                ax.plot(x.rate, x.rpa, color=COL[rule], linewidth=1.6, marker='o', markersize=3, label=LAB[rule])
        ax.set_title(name, fontsize=8.5, loc='left')
        ax.set_xticks(RATES)
        ax.tick_params(labelsize=7)
        for sp_ in ('top', 'right'):
            ax.spines[sp_].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle('Figure 2, per dataset: RPA of NDCG@10 (EASE) vs keep rate (%)', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ('png', 'pdf'):
        fig.savefig(f'results/exp2/figure2_per_dataset.{ext}', dpi=150)
    piv = S.assign(cell=S.apply(lambda r: f"{r['mean']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]", axis=1)).pivot(index='rule', columns='rate', values='cell')
    print(piv.loc[[r for r in COL if r in piv.index]].fillna('').to_markdown())


if __name__ == '__main__':
    main()
