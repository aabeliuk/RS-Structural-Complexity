"""
Structural-complexity metrics as a function of the perturbation fraction p.

Reads results/approximation_check_summary.csv (written by approximation_check.py)
and uses the p sweep (alpha and k at their defaults) to show, per dataset:

    d_spec(p)       spectral distance, mean |sigma_tilde_i - sigma_i(M^P)|
    RMSE_SC(p)      normalised reconstruction error on the perturbed entries
    sin(theta)(p)   rotation of the top-k right singular subspace (fixed-vector assumption)

No experiment is re-run. Outputs:
    plots/distance_vs_p.{pdf,png}        one thin line per dataset, bold median
    results/distance_vs_p.csv            d_spec, RMSE_SC, sin(theta) per dataset and p
    results/distance_vs_p_slopes.csv     log-log slope of d_spec in p per dataset
                                         (1 = linear in p) and d_spec/p at each p

Usage:
    python plot_distance_vs_p.py
    python plot_distance_vs_p.py --label 5      # name the 5 highest and 5 lowest datasets
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR, PLOTS_DIR = 'results/', 'plots/'
COLOR_MEDIAN = '#257de0'
COLOR_REAL = '#6b6b6b'
COLOR_SYNTH = '#f47230'

PANELS = [
    ('d_spec', r'$d_{\mathrm{spec}}$', True),
    ('rmse_sc', r'$\mathrm{RMSE_{SC}}$', False),
    ('sin_theta_mean', r'$\overline{\sin\theta}$ (right vectors $V$)', False),
]


def load():
    s = pd.read_csv(os.path.join(RESULTS_DIR, 'approximation_check_summary.csv'))
    d = s[s.sweep.isin(['p', 'default'])].copy()
    return d.sort_values(['kind', 'dataset', 'p'])


def slopes(d):
    """Log-log slope of d_spec against p for each dataset (1 = proportional to p)."""
    rows = []
    for (kind, name), g in d.groupby(['kind', 'dataset']):
        g = g[g.d_spec > 0]
        row = {'dataset': name, 'kind': kind}
        row['loglog_slope'] = np.polyfit(np.log(g.p), np.log(g.d_spec), 1)[0] if len(g) >= 2 else np.nan
        for _, r in g.iterrows():
            row[f'd_spec_over_p@{r.p:g}'] = r.d_spec / r.p
        rows.append(row)
    return pd.DataFrame(rows)


def plot(d, n_label):
    plt.rcParams.update({
        'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
        'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
        'axes.axisbelow': True, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.dpi': 300,
    })
    real = d[d.kind == 'real']
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for ax, (col, ylabel, loglog) in zip(axes, PANELS):
        for kind, color, ls in [('real', COLOR_REAL, '-'), ('synthetic', COLOR_SYNTH, '--')]:
            for i, (_, g) in enumerate(d[d.kind == kind].groupby('dataset')):
                ax.plot(g.p, g[col], color=color, lw=0.7, alpha=0.45, ls=ls,
                        label={'real': 'Real dataset', 'synthetic': 'Synthetic'}[kind] if i == 0 else None)
        if len(real):
            med = real.groupby('p')[col].median()
            ax.plot(med.index, med.values, color=COLOR_MEDIAN, lw=2.2, marker='o', ms=4,
                    label='Median, real datasets')
        if n_label and len(real):
            last = real[real.p == real.p.max()].sort_values(col)
            picks = pd.concat([last.head(n_label), last.tail(n_label)]).drop_duplicates('dataset')
            for _, r in picks.iterrows():
                t = ax.annotate(r.dataset, (r.p, r[col]), xytext=(3, 0), textcoords='offset points',
                                fontsize=5.5, va='center', color='#333333', annotation_clip=False)
                t.set_in_layout(False)
        if loglog:
            ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('Perturbation fraction $p$')
        ax.set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(PLOTS_DIR, f'distance_vs_p.{ext}'))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--label', type=int, default=0, help='name the N highest and N lowest real datasets')
    args = ap.parse_args()
    os.makedirs(PLOTS_DIR, exist_ok=True)

    d = load()
    cols = ['dataset', 'kind', 'p', 'd_spec', 'rmse_sc', 'sin_theta_mean', 'offdiag_share']
    d[cols].to_csv(os.path.join(RESULTS_DIR, 'distance_vs_p.csv'), index=False)
    sl = slopes(d)
    sl.to_csv(os.path.join(RESULTS_DIR, 'distance_vs_p_slopes.csv'), index=False)
    plot(d, args.label)

    real = d[d.kind == 'real']
    print('Median over real datasets:')
    print(real.groupby('p')[['d_spec', 'rmse_sc', 'sin_theta_mean']].median().round(4).to_string())
    r = sl[sl.kind == 'real'].loglog_slope
    print(f"\nlog-log slope of d_spec in p (1 = linear): median {r.median():.3f}, "
          f"min {r.min():.3f}, max {r.max():.3f}")
    # does the ranking of datasets depend on p?
    wide = real.pivot(index='dataset', columns='p', values='d_spec')
    if 0.1 in wide.columns and len(wide) >= 3:
        rho = wide.corr(method='spearman')[0.1].round(3)
        print('\nSpearman of the d_spec ranking at each p with the ranking at p = 0.1:')
        print(rho.to_string())
    print(f"\nwrote {PLOTS_DIR}distance_vs_p.pdf/.png, {RESULTS_DIR}distance_vs_p.csv, "
          f"{RESULTS_DIR}distance_vs_p_slopes.csv")


if __name__ == '__main__':
    main()
