"""EXPLORATORY (2026-12-15): pop_tail, S_rel vs pop_tail, stored long-tail paired differences, absolute long-tail
differences, the restriction to datasets with full-data long-tail NDCG@10 > 0.005, and the overall-vs-long-tail figure.
Overall RPA: RecBole EASE (exp6_report.overall); long-tail: own EASE evaluation (exp6_report.longtail)."""
import glob
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import exp6_report as R

RULES = ['SC_low', 'Srank', 'pop_head', 'pop_tail', 'CE_low', 'comb', 'Srel', 'Random']
COL = {'SC_low': '#257de0', 'Srank': '#6a4ce2', 'pop_head': '#f2a600', 'pop_tail': '#ee7fac', 'CE_low': '#00b894',
       'comb': '#008a17', 'Srel': '#f47230', 'Random': '#666666'}


def cell(v):
    m, lo, hi, n = R.boot(v)
    return f'{m:+.4f} [{lo:+.4f}, {hi:+.4f}] ({int((np.asarray(v)[np.isfinite(v)] > 0).sum())}/{n})'


def main():
    D = R.overall()
    L = R.longtail()
    full = pd.DataFrame([json.load(open(f)) for f in glob.glob('results/exp6/longtail/*__full_qNone.json')]).set_index('dataset')
    L['abs_diff'] = L.ndcg_longtail - L.dataset.map(full.ndcg_longtail)
    ok = list(full[full.ndcg_longtail > 0].index)                       # long-tail RPA defined (excludes steam)
    big = list(full[full.ndcg_longtail > 0.005].index)
    print('EXPLORATORY. EASE; keep 50% and 70%. Mean [bootstrap 95% CI] (datasets positive / n).\n')
    print(f'Long-tail datasets with RPA defined: {len(ok)}; with full-data long-tail NDCG@10 > 0.005: {len(big)} ({", ".join(big)})\n')
    rows = []
    for q in (50, 70):
        wo = D[D.q == q].pivot(index='dataset', columns='rule', values='rpa')
        wl = L[L.q == q].pivot(index='dataset', columns='rule', values='rpa').loc[ok]
        wa = L[L.q == q].pivot(index='dataset', columns='rule', values='abs_diff')
        for r in RULES:
            rows.append(dict(q=q, rule=r, overall_rpa_20=cell(wo[r]), overall_rpa_11=cell(wo.loc[ok, r]),
                             longtail_rpa_11=cell(wl[r]), longtail_abs_diff_11=cell(wa.loc[ok, r]),
                             longtail_rpa_7=cell(wl.loc[big, r]), longtail_abs_diff_7=cell(wa.loc[big, r])))
    print('1. Every rule: overall RPA (20 and the same 11), long-tail RPA, long-tail absolute NDCG@10 difference from full data\n')
    print(pd.DataFrame(rows).to_markdown(index=False))
    pairs = [('Srel', 'pop_tail'), ('SC_low', 'pop_head'), ('SC_low', 'Random'), ('Srank', 'pop_head'), ('pop_tail', 'pop_head')]
    rows = []
    for q in (50, 70):
        wo = D[D.q == q].pivot(index='dataset', columns='rule', values='rpa')
        wl = L[L.q == q].pivot(index='dataset', columns='rule', values='rpa').loc[ok]
        wa = L[L.q == q].pivot(index='dataset', columns='rule', values='abs_diff')
        for a, b in pairs:
            rows.append(dict(q=q, pair=f'{a} - {b}', overall_20=cell(wo[a] - wo[b]), longtail_rpa_11=cell(wl[a] - wl[b]),
                             longtail_abs_11=cell(wa.loc[ok, a] - wa.loc[ok, b]), longtail_rpa_7=cell(wl.loc[big, a] - wl.loc[big, b]),
                             longtail_abs_7=cell(wa.loc[big, a] - wa.loc[big, b])))
    print('\n2-4. Paired differences (overall RPA; long-tail RPA and absolute NDCG@10 difference; all 11 and the 7 with full-data '
          'long-tail NDCG@10 > 0.005)\n')
    print(pd.DataFrame(rows).to_markdown(index=False))
    # figure
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    wo = D[D.q == 50].pivot(index='dataset', columns='rule', values='rpa').loc[ok]
    wl = L[L.q == 50].pivot(index='dataset', columns='rule', values='rpa').loc[ok]
    for r in RULES:
        xm, xl, xh, _ = R.boot(wo[r]); ym, yl, yh, _ = R.boot(wl[r])
        ax.errorbar(xm, ym, xerr=[[xm - xl], [xh - xm]], yerr=[[ym - yl], [yh - ym]], fmt='o', color=COL[r], ms=7, capsize=3, label=r)
        off, ha = {'Srank': ((-6, 6), 'right'), 'CE_low': ((-6, -12), 'right')}.get(r, ((6, 4), 'left'))
        ax.annotate(r, (xm, ym), xytext=off, textcoords='offset points', fontsize=8, color='#333333', ha=ha)
    ax.axhline(0, color='#999999', linewidth=0.8); ax.axvline(0, color='#999999', linewidth=0.8)
    ax.set_xlabel('overall RPA of NDCG@10 (RecBole EASE)'); ax.set_ylabel('long-tail RPA of NDCG@10 (items outside the top 10%)')
    ax.set_title('Keep 50%: overall vs long-tail RPA, mean over 11 datasets, 95% CI', loc='left', fontsize=10)
    ax.set_yscale('symlog', linthresh=1)
    yt = [-1, -0.5, 0, 0.5, 1, 2, 4, 6]
    ax.set_yticks(yt); ax.set_yticklabels([f'{t:g}' for t in yt])
    ax.text(0.99, 0.01, 'EXPLORATORY; y axis symlog (linear within ±1)', transform=ax.transAxes, ha='right', va='bottom',
            fontsize=7, color='#666666')
    for s_ in ('top', 'right'):
        ax.spines[s_].set_visible(False)
    ax.grid(True, color='#e5e5e5', linewidth=0.6)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'results/exp6/overall_vs_longtail_q50.{ext}', dpi=200)


if __name__ == '__main__':
    main()
