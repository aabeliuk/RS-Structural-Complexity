"""
EXPLORATORY (2026-12-12; EXP4_DEVIATIONS: guard removed, nothing on the added datasets is confirmatory).
The rank sweep of exp4_ksweep2.py extended to the 10 added datasets with identical code and settings
(relocation on, 5 draws, seed 42; plain k 1-5; plain/corrected/correction only k 10/50/200; flat U V' at
50/200; full spectrum, 2 draws, where min(n, m) <= 6000).
Check: at k = 50 the corrected and correction-off recalls reproduce, draw by draw, the readout Phase 2 run
on the same datasets (same code path, same seed; the first 5 of its 10 draws).
  nice -n 19 python exp4_ksweep30.py run <procs>  |  check  |  report
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import exp1_study_analysis as A
import exp4_ksweep2 as K2

ADDED = ['gowalla', 'foursquare_TKY', 'tmall-buy', 'retailrocket-view', 'ta-feng', 'mind', 'Amazon_Electronics',
         'KGRec-music', 'Amazon_Clothing_Shoes_and_Jewelry', 'Alibaba-iFashion']
MAIN = list(K2.MAIN)
K2.MAIN = MAIN + ADDED          # guard widened (EXP4_DEVIATIONS 2026-12-12)
K2.K.MAIN = K2.MAIN
KS = ['1', '2', '3', '5', '10', '50', '200', 'full']


def check():
    worst = 0.0
    for d in ADDED:
        s = json.load(open(f'results/exp4/ksweep2/{d}.json'))['draws']['50']
        p = json.load(open(f'results/exp4/readouts_phase2/{d}.json'))['reloc_on']['draws']
        for i, x in enumerate(s):
            for a, b in [('corrected', 'corrected'), ('plain', 'plain'), ('pop', 'pop')]:
                worst = max(worst, abs(x[a] - p[i][b]['R1mic']))
    print(f'k = 50, 10 added datasets x 5 draws: max |sweep - Phase 2| over corrected, correction-off and popularity recall = {worst:.2e}')
    return worst


def tables(G, fu, subset, label):
    cell = lambda r: f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')
    G = G[G.dataset.isin(subset)]
    out = [f'\n## {label} ({len(subset)} datasets)\n']
    rows = []
    for k in KS:
        x = G[G.k == k]
        if x.empty:
            continue
        w = x.pivot(index='dataset', columns='score', values='recall')
        row = dict(k=k, n=len(w), **{c: w[c].mean() for c in ['plain', 'corrected', 'correction_only', 'flat'] if c in w},
                   popularity=x.groupby('dataset')['pop'].first().mean())
        if 'corrected' in w:
            dd = (w.corrected - w.plain).dropna()
            m = dd.values[np.random.RandomState(0).randint(0, len(dd), size=(2000, len(dd)))].mean(axis=1)
            row['corrected_minus_plain'] = f"{dd.mean():+.5f} [{np.percentile(m, 2.5):+.5f}, {np.percentile(m, 97.5):+.5f}]"
            row['positive'] = f'{(dd > 0).sum()}/{len(dd)}'
        rows.append(row)
    out.append('1 and 3. Mean recall per k, popularity, corrected - plain\n\n' + pd.DataFrame(rows).to_markdown(index=False, floatfmt='.4f'))
    rows = []
    for k in KS:
        for sc in ['plain', 'corrected', 'correction_only', 'flat']:
            x = G[(G.k == k) & (G.score == sc)].set_index('dataset')
            if len(x) < 4:
                continue
            X = fu[[A.PRIMARY, 'gini_item_pop', 'sparsity']].join(x.gain.rename('g'), how='inner')
            rows.append(dict(k=k, score=sc, n=len(X), target=cell(A.corr(X, 'g', A.PRIMARY)[0]),
                             partial_gini=cell(A.corr(X, 'g', A.PRIMARY, ['gini_item_pop'])[0]),
                             partial_sparsity=cell(A.corr(X, 'g', A.PRIMARY, ['sparsity'])[0])))
    R = pd.DataFrame(rows)
    out.append('\n2. Spearman of log(recall / popularity) with the primary target\n\n' + R.to_markdown(index=False))
    pl = G[G.score == 'plain'].sort_values('recall').groupby('dataset').last()
    co = G[(G.score == 'correction_only') & (G.k == '50')].set_index('dataset')
    T = pd.DataFrame({'best_plain_k': pl.k, 'best_plain_recall': pl.recall, 'correction_only_k50': co.recall, 'popularity': co['pop']})
    T['correction_only_higher'] = T.correction_only_k50 > T.best_plain_recall
    out.append(f'\n4. Per dataset: best plain rank vs correction only at k = 50 (correction only higher on '
               f'{int(T.correction_only_higher.sum())} of {len(T)})\n\n' + T.round(4).to_markdown())
    return '\n'.join(out), R


def report():
    L = K2.long()
    L['gain'] = np.log(L.recall / L['pop'])
    G = L.groupby(['dataset', 'k', 'score']).agg(recall=('recall', 'mean'), pop=('pop', 'mean'), gain=('gain', 'mean'),
                                                  draws=('draw', 'count')).reset_index()
    fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
    assert set(G.dataset) == set(MAIN + ADDED), sorted(set(MAIN + ADDED) - set(G.dataset))
    print('EXPLORATORY. Rank sweep, relocation on, 5 draws (full spectrum: pilot datasets 5, others 2). Nothing on the '
          '10 added datasets is confirmatory (EXP4_DEVIATIONS 2026-12-12).')
    print('Full spectrum available on:', sorted(G[G.k == 'full'].dataset.unique()))
    res = {}
    for subset, label in [(ADDED, '10 added'), (MAIN, '20 main'), (MAIN + ADDED, 'all 30')]:
        txt, R = tables(G, fu, subset, label)
        print(txt)
        res[label] = R
    G.assign(group=np.where(G.dataset.isin(MAIN), 'main', 'added')).to_csv('results/exp4/ksweep2_values_30.csv', index=False)
    # figures (all 30)
    agg = G.groupby(['k', 'score']).recall.mean().unstack()
    agg = agg.loc[[k for k in KS if k in agg.index and k != 'full']]
    xs = agg.index.astype(float)
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    for c, col, lab in [('plain', '#666666', "plain U S V'"), ('corrected', '#257de0', "corrected U S~ V'"), ('correction_only', '#f47230', 'correction only')]:
        ok = agg[c].notna()
        ax[0].plot(xs[ok], agg[c][ok], marker='o', color=col, linewidth=2, label=lab)
    ax[0].axhline(G.groupby('dataset')['pop'].first().mean(), color='#008a17', linestyle='--', linewidth=1.5, label='item popularity')
    ax[0].set_xscale('log'); ax[0].set_xlabel('k'); ax[0].set_ylabel('mean pooled recall (raw), 30 datasets')
    ax[0].set_title('A. Recall of the removed interactions', loc='left', fontsize=10); ax[0].legend(frameon=False, fontsize=8)
    R = res['all 30']
    for c, col in [('plain', '#666666'), ('corrected', '#257de0'), ('correction_only', '#f47230')]:
        x = R[(R.score == c) & (R.k != 'full')]
        ax[1].plot(x.k.astype(float), [float(t.split()[0]) for t in x.target], marker='o', color=col, linewidth=2, label=c)
    ax[1].axhline(0, color='#999999', linewidth=0.8)
    ax[1].set_xscale('log'); ax[1].set_xlabel('k'); ax[1].set_ylabel('Spearman with the primary target (30 datasets)')
    ax[1].set_title('B. log(recall / popularity) vs target', loc='left', fontsize=10); ax[1].legend(frameon=False, fontsize=8)
    w = G[G.k == '200'].pivot(index='dataset', columns='score', values='recall')
    D = pd.DataFrame({'diff': w.corrected - w.plain, 'ipu': fu.mean_inter_per_user.loc[w.index]})
    for grp, col in [('main', '#257de0'), ('added', '#f47230')]:
        sub = D[D.index.isin(MAIN if grp == 'main' else ADDED)]
        ax[2].scatter(sub.ipu, sub['diff'], color=col, s=34, edgecolor='white', linewidth=1, label=f'{grp} datasets', zorder=3)
    for name, r in D.iterrows():
        ax[2].annotate(name.replace('_and_Gourmet_Food', '').replace('_Shoes_and_Jewelry', '').replace('_and_TV', ''),
                       (r.ipu, r['diff']), xytext=(3, 3), textcoords='offset points', fontsize=6, color='#555555')
    ax[2].axhline(0, color='#999999', linewidth=0.8)
    ax[2].set_xscale('log'); ax[2].set_xlabel('interactions per user (log scale)'); ax[2].set_ylabel('corrected - plain recall, k = 200')
    ax[2].set_title('C. Effect of the correction at k = 200', loc='left', fontsize=10); ax[2].legend(frameon=False, fontsize=8)
    for a_ in ax:
        a_.grid(True, color='#e5e5e5', linewidth=0.6)
        for s_ in ('top', 'right'):
            a_.spines[s_].set_visible(False)
    fig.suptitle('Rank sweep (exploratory), relocation on, all 30 datasets', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ('png', 'pdf'):
        fig.savefig(f'results/exp4/ksweep2_figure_30.{ext}', dpi=200)
    print(f"\nFigure C, Spearman(corrected - plain at k = 200, interactions per user), 30 datasets: "
          f"{D.corr(method='spearman').iloc[0, 1]:+.3f}")


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'run':
        with Pool(int(sys.argv[2])) as p:
            p.map(K2.job, ADDED, chunksize=1)
    elif cmd == 'check':
        check()
    else:
        report()
