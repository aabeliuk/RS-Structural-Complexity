"""
Experiment 1 study: correlation figures, one per metric and cutoff (main 20 datasets), from
results/exp1_study/analysis/correlations_by_metric_main.csv (no new statistics).
Each figure: three panels (log(best/most-popular), log(best/random), raw best score [exploratory]),
Spearman rho with bootstrap 95% CI for every predictor and baseline.
Output: results/exp1_study/analysis/figures_corr/corr_<metric>.png / .pdf
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

A = 'results/exp1_study/analysis/'
OUTD = A + 'figures_corr/'
OURS = ['RMSE_SC normalised (binary)', 'd_spec (binary)', 'RMSE_SC raw (binary)', 'RMSE_SC normalised (ratings)',
        'd_spec (ratings)']
BLUE, GREY, TEXT, MUTED, GRID = '#257de0', '#666666', '#191919', '#666666', '#e5e5e5'
PANELS = [('log(best / most-popular)', 'log(best / most-popular)\nprimary target family'),
          ('log(best / random)', 'log(best / random)'),
          ('raw best score', 'raw best score\nEXPLORATORY (not in the design)')]


def main():
    os.makedirs(OUTD, exist_ok=True)
    L = pd.read_csv(A + 'correlations_by_metric_main.csv')
    plt.rcParams.update({'font.size': 8.5, 'font.family': 'DejaVu Sans', 'axes.edgecolor': GREY,
                         'xtick.color': MUTED, 'ytick.color': TEXT})
    for metric in L.metric.unique():
        fig, axes = plt.subplots(1, 3, figsize=(12, 5.2), sharey=True)
        for ax, (key, title) in zip(axes, PANELS):
            d = L[(L.metric == metric) & L.target.str.startswith(key)].set_index('variable')
            order = list(d.index)                                  # table order: ours first, then baselines
            y = range(len(order))[::-1]
            ax.axvline(0, color='#999999', linewidth=0.9, zorder=1)
            ax.axhline(len(order) - len(OURS) - 0.5, color=GRID, linewidth=1, zorder=1)
            for yy, v in zip(y, order):
                r = d.loc[v]
                c = BLUE if v in OURS else GREY
                sig = r.ci_lo > 0 or r.ci_hi < 0
                ax.plot([r.ci_lo, r.ci_hi], [yy, yy], color=c, linewidth=2, solid_capstyle='round', zorder=2)
                ax.scatter([r.rho], [yy], s=42, zorder=3, linewidths=1.6,
                           facecolor=c if sig else 'white', edgecolor=c)
                ax.annotate(f'{r.rho:+.2f}' + (f'  n={int(r.n)}' if r.n != 20 else ''), (r.ci_hi, yy),
                            xytext=(5, -3), textcoords='offset points', fontsize=7, color=MUTED, zorder=4,
                            bbox=dict(boxstyle='square,pad=0.1', facecolor='white', edgecolor='none'))
            ax.set_xlim(-1.05, 1.25)
            ax.set_xticks([-1, -0.5, 0, 0.5, 1])
            ax.grid(axis='x', color=GRID, linewidth=0.6, zorder=0)
            ax.set_yticks(list(y))
            ax.set_yticklabels(order)
            ax.set_title(title, fontsize=9, color=TEXT, loc='left')
            ax.set_xlabel('Spearman rho, 95% bootstrap CI')
            for s in ('top', 'right', 'left'):
                ax.spines[s].set_visible(False)
            ax.tick_params(axis='y', length=0)
        handles = [Line2D([], [], color=BLUE, marker='o', linewidth=2, label='our metrics'),
                   Line2D([], [], color=GREY, marker='o', linewidth=2, label='baselines'),
                   Line2D([], [], color=GREY, marker='o', linestyle='', markerfacecolor=GREY, label='CI excludes 0'),
                   Line2D([], [], color=GREY, marker='o', linestyle='', markerfacecolor='white', label='CI includes 0')]
        fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8)
        fig.suptitle(f'Correlation with performance, {metric} (20 main datasets; dataset values = mean over seeds)',
                     x=0.01, ha='left', fontsize=10, color=TEXT)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        name = metric.replace('@', '_at_')
        for ext in ('png', 'pdf'):
            fig.savefig(OUTD + f'corr_{name}.{ext}', dpi=200)
        plt.close(fig)
        print(OUTD + f'corr_{name}.png')


if __name__ == '__main__':
    main()
