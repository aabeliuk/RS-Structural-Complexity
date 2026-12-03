"""
Experiment 1 rerun: relative performance targets (existing results only, no training).

Per instance and metric (P/NDCG/MRR/R@10, RecBole definitions, averaged over test users):
  best     test value of the best-of model (highest validation NDCG@10 among the 9 models
           complete on every instance), or of a fixed model
  mostpop  exact most-popular ranking (metrics.csv, exp1_rerun.most_popular_reference)
  random   expected value of a uniform random ranking of the user's candidates (catalog
           minus training and validation items, as RecBole masks for test), analytic:
             P = |P|/N, R = min(10, N)/N, NDCG = sum_r (|P|/N) d_r / IDCG,
             MRR = sum_r (1/r) Pr(first hit at rank r) (hypergeometric)
Targets: log(best / mostpop) [primary], log(best / random), log(mostpop / random).
A zero value is replaced by the smallest value attainable with one hit (one user, rank 10);
the number of replacements is reported. Logs are averaged over the samples of a dataset.

Tables (one point per dataset): Spearman with 95% bootstrap CI over datasets (2,000
resamples), Holm within each table; partial Spearman of our metrics controlling for
(a) sparsity, (b) interactions per user, (c) both; |rho| difference between each of our
metrics and each baseline (paired bootstrap). Versions: best-of, fixed LightGCN, fixed
NeuMF; all datasets and without the datasets below the 100k budget.
Outputs: results/exp1_rerun/relative/*.csv, report.txt; plots/exp1_relative_figure1_*.{png,pdf}
"""

import glob
import json
import os
import pickle
from multiprocessing import Pool

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from exp1_rerun import BELOW_BUDGET
from exp1_statistics import holm, spearman

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument('--k', type=int, default=10, choices=[10, 20])
K = _ap.parse_known_args()[0].k
OUT = 'results/exp1_rerun/relative/' if K == 10 else f'results/exp1_rerun/relative_k{K}/'
DISC = 1.0 / np.log2(np.arange(2, K + 2))
METRICS = ['precision', 'ndcg', 'mrr', 'recall']
MLAB = {'precision': f'P@{K}', 'ndcg': f'NDCG@{K}', 'mrr': f'MRR@{K}', 'recall': f'R@{K}'}
BEST_SET = ['BPR', 'CDAE', 'DMF', 'ItemKNN', 'LightGCN', 'MultiDAE', 'NeuMF', 'RecVAE', 'SGL']
OURS = {'sc_rmse_raw_binary': 'RMSE_SC raw (binary)', 'sc_rmse_norm_binary': 'RMSE_SC norm (binary)',
        'd_spec_binary': 'd_spec (binary)', 'sc_rmse_raw_ratings': 'RMSE_SC raw (ratings)',
        'sc_rmse_norm_ratings': 'RMSE_SC norm (ratings)', 'd_spec_ratings': 'd_spec (ratings)'}
BASELINES = {'svd_rmse_binary': 'SVD RMSE (binary)', 'sparsity': 'sparsity', 'effective_rank_k50': 'eff. rank',
             'mean_inter_per_user': 'inter/user', 'gini_item_pop': 'pop. Gini', 'entropy_item_pop': 'pop. entropy',
             'n_items_catalog': 'n_items', 'n_users': 'n_users'}
CONTROLS = {'a: sparsity': ['sparsity'], 'b: inter/user': ['mean_inter_per_user'],
            'c: both': ['sparsity', 'mean_inter_per_user']}
TARGETS = {'log(best/mostpop)': ('best', 'mostpop'), 'log(best/random)': ('best', 'random'),
           'log(mostpop/random)': ('mostpop', 'random')}
N_BOOT = 2000


def random_reference(sp):
    """Expected P/R/NDCG/MRR@10 of a uniform random ranking, per user, averaged; and the
    smallest non-zero value attainable with one hit."""
    tr, va, te, n_items = sp['train'], sp['valid'], sp['test'], len(sp['items'])
    seen = pd.concat([tr, va]).groupby('user_id')['item_id'].nunique()
    pos = te.groupby('user_id')['item_id'].nunique()
    rows = []
    for u, p in pos.items():
        N = n_items - int(seen.get(u, 0))
        k = min(K, N)
        hit = p / N
        idcg = DISC[:min(p, K)].sum()
        # Pr(first hit at rank r): draws without replacement
        mrr, none = 0.0, 1.0
        for r in range(1, k + 1):
            f = p / (N - r + 1)
            mrr += none * f / r
            none *= 1 - f
        rows.append((hit * k / K, k / N, hit * DISC[:k].sum() / idcg, mrr))
    rnd = dict(zip(METRICS, np.mean(rows, axis=0)))
    U = len(pos)
    floor = {'precision': 1 / (K * U), 'recall': 1 / (pos.max() * U),
             'ndcg': DISC[K - 1] / (DISC[:min(int(pos.max()), K)].sum() * U), 'mrr': (1 / K) / U}
    return rnd, floor


def partial(x, y, Z):
    rx, ry = rankdata(x), rankdata(y)
    R = np.column_stack([np.ones(len(x))] + [rankdata(z) for z in Z.T])
    res = lambda a: a - R @ np.linalg.lstsq(R, a, rcond=None)[0]
    return np.corrcoef(res(rx), res(ry))[0, 1]


def table(args):
    per_ds, label, seed = args
    rng = np.random.default_rng(seed)
    ycols = [c for c in per_ds.columns if c.startswith('y|')]
    xs = [c for c in list(OURS) + list(BASELINES) if per_ds[c].notna().sum() >= 8]
    corr, part, vs = [], [], []
    for x in xs:
        for y in ycols:
            d = per_ds[list(dict.fromkeys([x, y, 'sparsity', 'mean_inter_per_user']))].dropna()
            r, p = spearmanr(d[x], d[y])
            draws = [spearman(*(d.iloc[i][[x, y]].to_numpy().T)) for i in
                     (rng.integers(0, len(d), len(d)) for _ in range(N_BOOT))]
            lo, hi = np.nanpercentile(draws, [2.5, 97.5])
            _, tgt, met = y.split('|')
            corr.append(dict(version=label, x=OURS.get(x, BASELINES.get(x)), target=tgt, metric=MLAB[met],
                             n=len(d), rho=r, p=p, ci_low=lo, ci_high=hi))
            if x in OURS:
                for cname, zs in CONTROLS.items():
                    pt = partial(d[x].values, d[y].values, d[zs].values)
                    pdraws = []
                    for _ in range(N_BOOT):
                        s = d.iloc[rng.integers(0, len(d), len(d))]
                        if all(s[c].nunique() > 2 for c in [x, y] + zs):
                            pdraws.append(partial(s[x].values, s[y].values, s[zs].values))
                    plo, phi = np.nanpercentile(pdraws, [2.5, 97.5])
                    part.append(dict(version=label, x=OURS[x], target=tgt, metric=MLAB[met], control=cname,
                                     n=len(d), rho=r, partial_rho=pt, ci_low=plo, ci_high=phi))
    for o in [c for c in OURS if c in xs]:
        for b in [c for c in BASELINES if c in xs]:
            for y in ycols:
                d = per_ds[[o, b, y]].dropna()
                point = abs(spearman(d[o].values, d[y].values)) - abs(spearman(d[b].values, d[y].values))
                draws = []
                for _ in range(N_BOOT):
                    s = d.iloc[rng.integers(0, len(d), len(d))]
                    draws.append(abs(spearman(s[o].values, s[y].values)) - abs(spearman(s[b].values, s[y].values)))
                lo, hi = np.nanpercentile(draws, [2.5, 97.5])
                _, tgt, met = y.split('|')
                vs.append(dict(version=label, ours=OURS[o], baseline=BASELINES[b], target=tgt, metric=MLAB[met],
                               n=len(d), diff_abs_rho=point, ci_low=lo, ci_high=hi))
    corr = pd.DataFrame(corr)
    corr['p_holm'] = np.nan
    for tgt in corr.target.unique():             # Holm within each target table
        sel = corr.target == tgt
        corr.loc[sel, 'p_holm'] = holm(corr.loc[sel, 'p'].values)
    return corr, pd.DataFrame(part), pd.DataFrame(vs)


def figure(per_ds, title, path):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), dpi=200)
    for i, (x, xl) in enumerate([('sc_rmse_raw_binary', 'RMSE_SC (binary, raw)'), ('d_spec_binary', 'd_spec (binary)')]):
        for j, met in enumerate(METRICS):
            ax = axes[i, j]
            y = f'y|log(best/mostpop)|{met}'
            d = per_ds[[x, y]].dropna()
            ax.scatter(d[x], d[y], s=28, color='#2166ac', alpha=0.8, edgecolor='white', linewidth=0.5)
            ax.axhline(0, color='black', linewidth=0.8, alpha=0.6)
            r, p = spearmanr(d[x], d[y])
            ax.set_title(f"log(best / most-popular), {MLAB[met]} vs {xl}\nSpearman r = {r:.2f}, p = {p:.2g}", fontsize=10)
            ax.set_xlabel(xl)
            ax.set_ylabel(f'log(best / most-popular) {MLAB[met]}')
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
    pd.set_option('display.width', 250)
    met = pd.read_csv('results/exp1_rerun/metrics.csv').set_index('instance')
    runs = pd.DataFrame([json.load(open(f)) for f in glob.glob('results/exp1_rerun/runs/*.json')])
    ok = runs[runs.status == 'success']
    # random reference and one-hit floor per instance
    rnd, floor = {}, {}
    for inst in met.index:
        with open(f'results/exp1_rerun/splits/{inst}.pkl', 'rb') as f:
            rnd[inst], floor[inst] = random_reference(pickle.load(f))
    rnd, floor = pd.DataFrame(rnd).T, pd.DataFrame(floor).T
    perf = {}
    if K == 10:
        mostpop = met[[f'mostpop_{m}@10' for m in METRICS]].rename(columns=lambda c: c[8:-3])
        b = ok[ok.model.isin(BEST_SET)]
        perf['best-of'] = b.loc[b.groupby('instance').valid_ndcg10.idxmax()].set_index('instance')[METRICS]
        for mdl in ['LightGCN', 'NeuMF']:
            perf[f'fixed {mdl}'] = ok[ok.model == mdl].set_index('instance')[METRICS]
    else:
        from exp1_rerun import most_popular_reference
        mp = {}
        for inst in met.index:
            with open(f'results/exp1_rerun/splits/{inst}.pkl', 'rb') as f:
                sp = pickle.load(f)
            mp[inst] = most_popular_reference(sp['train'], sp['valid'], sp['test'], pd.Index(sp['items']), K=K)
        mostpop = pd.DataFrame(mp).T[METRICS]
        r20 = pd.DataFrame([json.load(open(f)) for f in glob.glob('results/exp1_rerun/runs_k20/*.json')])
        r20 = r20[r20.status == 'success']
        r20 = r20.rename(columns={f'test_{m}@{K}': f'{m}_k' for m in METRICS})
        cols = {f'{m}_k': m for m in METRICS}
        perf['best-of'] = r20[r20.is_best_of].set_index('instance')[list(cols)].rename(columns=cols)
        for mdl in ['LightGCN', 'NeuMF']:
            perf[f'fixed {mdl}'] = r20[r20.model == mdl].set_index('instance')[list(cols)].rename(columns=cols)

    lines, jobs, inst_tables = [], [], {}
    xcols = list(OURS) + list(BASELINES)
    for vname, P in perf.items():
        P = P.reindex(met.index)
        vals = {'best': P, 'mostpop': mostpop, 'random': rnd}
        repl = {}
        for k in ('best', 'mostpop'):
            zero = vals[k] <= 0
            repl[k] = int(zero.values.sum())
            vals[k] = vals[k].where(~zero, floor)
        lines.append(f"{vname}: zero values replaced by the one-hit floor: best {repl['best']}, "
                     f"mostpop {repl['mostpop']} (of {len(met) * 4} instance x metric values); "
                     f"instances with any replacement: best {int((P <= 0).any(axis=1).sum())}, "
                     f"mostpop {int((mostpop <= 0).any(axis=1).sum())}")
        inst = met[['dataset'] + xcols].copy()
        for tname, (a, c) in TARGETS.items():
            for m in METRICS:
                inst[f'y|{tname}|{m}'] = np.log(vals[a][m] / vals[c][m])
        for m in METRICS:
            inst[f'raw_best_{m}'], inst[f'raw_mostpop_{m}'], inst[f'raw_random_{m}'] = P[m], mostpop[m], rnd[m]
        inst_tables[vname] = inst
        per_ds_all = inst.groupby('dataset').mean(numeric_only=True)
        for sname, drop in [('all', []), ('without below-budget', BELOW_BUDGET)]:
            per_ds = per_ds_all[~per_ds_all.index.isin(drop)]
            jobs.append((per_ds, f'{vname} | {sname}', 100 + len(jobs)))
            if vname == 'best-of':
                figure(per_ds, f"Figure 1, relative performance: best-of models, {sname}, one point per dataset, "
                       f"n = {len(per_ds)}", f"plots/exp1_relative_figure1_bestof_{sname.replace(' ', '_')}" + ('' if K == 10 else f'_k{K}'))
    with Pool(6) as pool:
        res = pool.map(table, jobs)
    corr = pd.concat([r[0] for r in res]); part = pd.concat([r[1] for r in res]); vs = pd.concat([r[2] for r in res])
    corr.to_csv(OUT + 'table1.csv', index=False); part.to_csv(OUT + 'partial.csv', index=False)
    vs.to_csv(OUT + 'ours_vs_baselines.csv', index=False)
    # per-dataset table, NDCG@10, best-of
    bi = inst_tables['best-of']
    pdt = bi.groupby('dataset').agg(best=('raw_best_ndcg', 'mean'), mostpop=('raw_mostpop_ndcg', 'mean'),
                                    random=('raw_random_ndcg', 'mean'),
                                    log_best_mostpop=('y|log(best/mostpop)|ndcg', 'mean'),
                                    log_best_random=('y|log(best/random)|ndcg', 'mean'),
                                    log_mostpop_random=('y|log(mostpop/random)|ndcg', 'mean'),
                                    instances=('d_spec_binary', 'size')).sort_values('log_best_mostpop')
    pdt.to_csv(OUT + 'per_dataset_ndcg.csv')
    for vname, inst in inst_tables.items():
        inst.to_csv(OUT + f"per_instance_{vname.replace(' ', '_')}.csv")
    lines.append(f'per-dataset NDCG@{K} (best-of), sorted by log(best/mostpop):\n' + pdt.round(4).to_string())
    with open(OUT + 'report.txt', 'w') as f:
        f.write('\n\n'.join(lines) + '\n')
    print('\n\n'.join(lines))


if __name__ == '__main__':
    main()
