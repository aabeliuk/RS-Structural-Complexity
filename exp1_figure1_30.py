"""Exploratory (existing results only): Figure 1 style scatter on all 30 datasets, CSV, rank residuals."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import exp1_study_analysis as A

OUT = 'results/exp1_study/'
fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
main = set(pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0).index)
sz = pd.read_csv(OUT + 'sizes.csv').set_index('dataset')
c6 = pd.concat([pd.read_csv('results/exp4/phase1_values.csv', index_col=0)['C6-gain (k=50)'],
                pd.read_csv('results/exp4/phase2_values.csv', index_col=0)['H10a']])
D = pd.DataFrame({'dataset': fu.index,
                  'group': ['main' if d in main else 'added' for d in fu.index],
                  'split_type': ['temporal' if sz.loc[d, 'has_timestamp'] else 'random' for d in fu.index],
                  'target': fu[A.PRIMARY].values, 'RMSE_SC_norm': fu.sc_rmse_norm_binary.values,
                  'd_spec': fu.d_spec_binary.values, 'C6_gain': c6.loc[fu.index].values,
                  'Gini': fu.gini_item_pop.values, 'SVD_RMSE': fu.svd_rmse_binary.values,
                  'sparsity': fu.sparsity.values, 'inter_per_user': fu.mean_inter_per_user.values})
D = D.sort_values('target', ascending=False).reset_index(drop=True)
D.to_csv(OUT + 'figure1_30datasets.csv', index=False, float_format='%.6g')
X = D.set_index('dataset').loc[fu.index]          # same row order as the analysis tables (same bootstrap resamples)
COL = {'main': '#257de0', 'added': '#f47230'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666',
                     'font.family': 'DejaVu Sans'})
fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), sharey=True)
for ax, (x, lab) in zip(axes, [('RMSE_SC_norm', 'A. normalised RMSE_SC'), ('d_spec', 'B. d_spec'), ('C6_gain', 'C. C6-gain (k = 50, seed-0 instance)')]):
    r, _ = A.corr(X, x, 'target')
    ax.grid(True, color='#e5e5e5', linewidth=0.6, zorder=0)
    ax.axhline(0, color='#999999', linewidth=0.8, zorder=1)
    for g in ('main', 'added'):
        d = X[X.group == g]
        ax.scatter(d[x], d.target, s=38, color=COL[g], edgecolor='white', linewidth=1.2, zorder=3)
    fig.canvas.draw()
    rr = fig.canvas.get_renderer(); area = ax.get_window_extent(rr); placed = []
    offs = [(4, 3), (4, -9), (-4, 3), (-4, -9), (4, 9), (4, -15), (-4, 9), (-4, -15), (6, 15), (6, -21), (-6, 15), (-6, -21)]
    for name, row in X.sort_values('target', ascending=False).iterrows():
        nm = {'Amazon_Grocery_and_Gourmet_Food': 'Amazon Grocery', 'Amazon_Movies_and_TV': 'Amazon Movies/TV',
              'Amazon_Clothing_Shoes_and_Jewelry': 'Amazon Clothing', 'Amazon_Electronics': 'Amazon Electronics'}.get(name, name)
        for dx, dy in offs:
            t = ax.annotate(nm, (row[x], row.target), xytext=(dx, dy), textcoords='offset points', fontsize=6.3,
                            color='#555555', ha='left' if dx > 0 else 'right', zorder=4)
            bb = t.get_window_extent(rr).expanded(1.02, 1.08)
            if bb.x0 >= area.x0 and bb.x1 <= area.x1 and bb.y0 >= area.y0 and bb.y1 <= area.y1 and not any(bb.overlaps(p) for p in placed):
                placed.append(bb); break
            t.remove()
        else:
            ax.annotate(nm, (row[x], row.target), xytext=(4, 3), textcoords='offset points', fontsize=6.3, color='#555555')
    ax.set_xlabel(lab.split('. ', 1)[1])
    ax.set_title(f"{lab.split('.')[0]}: Spearman {r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}], n = 30", loc='left', fontsize=9.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel('log(best NDCG@10 / most-popular NDCG@10)\nmean over seeds')
fig.legend(handles=[Line2D([], [], marker='o', linestyle='', color=COL[g], label=l) for g, l in [('main', '20 main datasets'), ('added', '10 added datasets')]],
           loc='upper right', frameon=False, ncol=2)
fig.suptitle('Predictors vs gain over most-popular, 30 datasets (exploratory)', x=0.01, ha='left', fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.95))
for ext in ('png', 'pdf'):
    fig.savefig(OUT + f'figure1_30datasets.{ext}', dpi=200)
# rank residuals
for x, lab in [('RMSE_SC_norm', 'Panel A (normalised RMSE_SC)'), ('d_spec', 'Panel B (d_spec)')]:
    rx, ry = rankdata(X[x]), rankdata(X.target)
    b, a = np.polyfit(rx, ry, 1)
    res = pd.Series(ry - (a + b * rx), index=X.index)
    top = res.abs().sort_values(ascending=False).head(5).index
    full = spearmanr(X[x], X.target)[0]
    print(f'\n{lab}: Spearman (n = 30) {full:+.3f}; five largest |rank residual| (rank of y minus rank predicted from x by OLS on ranks):\n')
    print(pd.DataFrame([dict(dataset=d, group=X.loc[d, 'group'], rank_residual=round(res[d], 1),
                             rho_leaving_out=round(spearmanr(X.drop(d)[x], X.drop(d).target)[0], 3)) for d in top]).to_markdown(index=False))
    print(f'  leaving all five out (n = 25): {spearmanr(X.drop(top)[x], X.drop(top).target)[0]:+.3f}')
