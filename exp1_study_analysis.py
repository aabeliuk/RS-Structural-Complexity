"""
Experiment 1 study, step 4: the pre-specified analysis (EXP1_DESIGN.md).

  python exp1_study_analysis.py table [--set main|extended]   instance and dataset tables, model sets
  python exp1_study_analysis.py stats [--set main|extended]   tests, tables, Figure 1, report

Analysis sets (clarification 2026-12-05): main = the 20 main datasets; extended = main + additions
(27). Best-of per instance: among the models that complete on every instance of the set, the model
with the highest validation NDCG@10 (ties broken by the fixed model order of the design); its test
values are used for every metric. Dataset values: mean over seeds (of the log ratios, and of the
predictors). Spearman across datasets; bootstrap 95% percentile CI over datasets (2,000 resamples,
seed 0, the same resamples for every statistic); Holm over H1 and H2 (two-sided p); partial Spearman
controlling for sparsity and mean interactions per user (rank residualisation).
Arm 1 results are never read here.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import exp1_study as S
import exp1_study_queue as Q

OUT = S.OUT + 'analysis/'
B, BOOT_SEED = 2000, 0
METRICS = ['precision', 'recall', 'ndcg', 'mrr']
PRIMARY = 'log_best_mp_ndcg@10'
OURS = {'sc_rmse_norm_binary': 'RMSE_SC normalised (binary)', 'd_spec_binary': 'd_spec (binary)'}
SECONDARY_OURS = {'sc_rmse_raw_binary': 'RMSE_SC raw (binary)', 'sc_rmse_norm_ratings': 'RMSE_SC normalised (ratings)',
                  'd_spec_ratings': 'd_spec (ratings)'}
BASELINES = {'sparsity': 'sparsity', 'effective_rank_k50': 'effective rank', 'svd_rmse_binary': 'SVD RMSE',
             'mean_inter_per_user': 'mean interactions per user', 'gini_item_pop': 'popularity Gini',
             'entropy_item_pop': 'popularity entropy (normalised)', 'items': 'n_items', 'users': 'n_users'}
HYP = {'H1': ('sc_rmse_norm_binary', -1), 'H2': ('d_spec_binary', +1)}
CONTROLS = ['sparsity', 'mean_inter_per_user']
FIXED = ['LightGCN', 'EASE']


def load_runs():
    return pd.DataFrame([json.load(open(f)) for f in glob.glob(S.OUT + 'runs/*.json')])


def set_instances(which):
    if which in ('sub14', 'sub14m'):         # 400k instances of the arm 1 datasets
        arm1_ds = {i.rsplit('__', 1)[0] for g, i in Q.instances() if g == 'arm1'}
        return [i for g, i in Q.instances() if g != 'arm1' and i.rsplit('__', 1)[0] in arm1_ds]
    groups = {'main': ['main'], 'extended': ['main', 'additions'], 'followup': ['main', 'additions', 'additions2'],
              'new3': ['additions2'], 'add7': ['additions'], 'arm1': ['arm1']}[which]
    return [i for g, i in Q.instances() if g in groups]


# ----------------------------------------------------------------------------------------------- table
def table(which):
    os.makedirs(OUT, exist_ok=True)
    insts = set_instances(which)
    runs = load_runs()
    runs = runs[runs.instance.isin(insts)]
    missing = [(i, m) for i in insts for m in Q.MODELS if not ((runs.instance == i) & (runs.model == m)).any()]
    assert not missing, f'runs missing: {missing[:5]}'
    ok = runs.status == 'success'
    complete = [m for m in Q.MODELS if ok[runs.model == m].sum() == len(insts)]
    if which in ('add7', 'new3', 'sub14', 'sub14m'):   # breakdowns use the model set of another analysis set
        parent = {'add7': 'extended', 'new3': 'followup', 'sub14': 'followup', 'sub14m': 'arm1'}[which]
        complete = [m for m in json.load(open(OUT + 'model_sets.json'))[parent] if m in complete]
    failed = {m: sorted(runs[(runs.model == m) & ~ok].instance) for m in Q.MODELS if m not in complete}
    sets_path = OUT + 'model_sets.json'
    sets = json.load(open(sets_path)) if os.path.exists(sets_path) else {}
    sets[which] = complete
    sets[which + '_failed'] = failed
    json.dump(sets, open(sets_path, 'w'), indent=1)
    inst = pd.read_csv(S.OUT + 'instances.csv').set_index('instance').loc[insts].reset_index()
    r = runs[ok & runs.model.isin(complete)].set_index(['instance', 'model'])
    rows, ties = [], 0
    for _, row in inst.iterrows():
        i = row.instance
        cand = r.loc[i]
        order = sorted(complete, key=lambda m: (-cand.loc[m, 'valid_ndcg@10'], complete.index(m)))
        best = order[0]
        ties += int(cand.loc[order[0], 'valid_ndcg@10'] == cand.loc[order[1], 'valid_ndcg@10'])
        out = dict(row)
        out.update(best_model=best, best_family=S.FAMILY[best], best_valid_ndcg10=cand.loc[best, 'valid_ndcg@10'])
        for K in (10, 20):
            for m in METRICS:
                out[f'best_test_{m}@{K}'] = cand.loc[best, f'test_{m}@{K}']
        for fm in FIXED:
            if fm in complete:
                out[f'{fm}_test_ndcg@10'] = cand.loc[fm, 'test_ndcg@10']
        for fam in dict.fromkeys(S.FAMILY[m] for m in complete):
            fms = [m for m in order if S.FAMILY[m] == fam]
            out[f'family_{fam}_model'] = fms[0]
            out[f'family_{fam}_test_ndcg@10'] = cand.loc[fms[0], 'test_ndcg@10']
        rows.append(out)
    it = pd.DataFrame(rows)
    # log ratios per instance
    for K in (10, 20):
        for m in METRICS:
            it[f'log_best_mp_{m}@{K}'] = np.log(it[f'best_test_{m}@{K}'] / it[f'mostpop_test_{m}@{K}'])
    it['log_best_random_ndcg@10'] = np.log(it['best_test_ndcg@10'] / it['random_test_ndcg@10'])
    it['log_mp_random_ndcg@10'] = np.log(it['mostpop_test_ndcg@10'] / it['random_test_ndcg@10'])
    for fm in FIXED:
        if f'{fm}_test_ndcg@10' in it:
            it[f'log_{fm}_mp_ndcg@10'] = np.log(it[f'{fm}_test_ndcg@10'] / it['mostpop_test_ndcg@10'])
    for c in [c for c in it if c.startswith('family_') and c.endswith('_test_ndcg@10')]:
        it['log_' + c.replace('_test_ndcg@10', '') + '_mp_ndcg@10'] = np.log(it[c] / it['mostpop_test_ndcg@10'])
    it = it.replace([np.inf, -np.inf], np.nan)
    it.to_csv(OUT + f'instance_table_{which}.csv', index=False)
    num = [c for c in it if c.startswith('log_')] + list(OURS) + list(SECONDARY_OURS) + list(BASELINES) + \
          ['best_test_ndcg@10', 'mostpop_test_ndcg@10', 'random_test_ndcg@10']
    ds = it.groupby('dataset')[num].mean()
    ds['seeds'] = it.groupby('dataset').size()
    ds['best_models'] = it.groupby('dataset').best_model.agg(lambda s: ', '.join(s))
    ds['has_ratings'] = it.groupby('dataset').has_ratings.first()
    ds.to_csv(OUT + f'dataset_table_{which}.csv')
    print(f'{which}: {len(insts)} instances, {len(ds)} datasets; complete models ({len(complete)}): {complete}; '
          f'failed: { {m: len(v) for m, v in failed.items()} }; valid-NDCG@10 ties at the top: {ties}')


# ----------------------------------------------------------------------------------------------- stats
def rank(a):
    return stats.rankdata(a)


def partial_rho(x, y, Z):
    """Spearman partial correlation: Pearson of the residuals of rank(x), rank(y) on [1, rank(Z)]."""
    A = np.column_stack([np.ones(len(x))] + [rank(z) for z in Z.T])
    rx, ry = rank(x), rank(y)
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    if ex.std() == 0 or ey.std() == 0:
        return np.nan
    return np.corrcoef(ex, ey)[0, 1]


def boot_idx(n):
    return np.random.RandomState(BOOT_SEED).randint(0, n, size=(B, n))


def corr(d, x, y, controls=None):
    """rho, two-sided p, bootstrap CI (and the bootstrap vector) on the rows of d with x and y present."""
    cols = [x, y] + (controls or [])
    dd = d[cols].dropna()
    n = len(dd)
    if n < 4:
        return dict(n=n, rho=np.nan, p=np.nan, lo=np.nan, hi=np.nan), np.full(B, np.nan)
    X, Y = dd[x].to_numpy(), dd[y].to_numpy()
    Z = dd[controls].to_numpy() if controls else None
    if controls:
        rho = partial_rho(X, Y, Z)
        k = len(controls)
        t = rho * np.sqrt((n - 2 - k) / max(1e-300, 1 - rho ** 2))
        p = 2 * stats.t.sf(abs(t), n - 2 - k)
    else:
        rho, p = stats.spearmanr(X, Y)
    bs = np.empty(B)
    for b, idx in enumerate(boot_idx(n)):
        if controls:
            bs[b] = partial_rho(X[idx], Y[idx], Z[idx])
        else:
            with np.errstate(all='ignore'):
                bs[b] = stats.spearmanr(X[idx], Y[idx])[0] if np.ptp(X[idx]) and np.ptp(Y[idx]) else np.nan
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(n=n, rho=rho, p=p, lo=lo, hi=hi), bs


def holm(ps):
    o = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def excl(r, sign):
    return bool((r['lo'] > 0) if sign > 0 else (r['hi'] < 0))


def run_stats(which):
    ds = pd.read_csv(OUT + f'dataset_table_{which}.csv', index_col=0)
    res = {}
    # primary
    prim = []
    for h, (x, sign) in HYP.items():
        r, _ = corr(ds, x, PRIMARY)
        rp, _ = corr(ds, x, PRIMARY, CONTROLS)
        prim.append(dict(hypothesis=h, predictor=OURS[x], predicted_sign='-' if sign < 0 else '+', n=r['n'],
                         rho=r['rho'], ci_lo=r['lo'], ci_hi=r['hi'], p=r['p'],
                         supported=excl(r, sign), partial_rho=rp['rho'], partial_ci_lo=rp['lo'],
                         partial_ci_hi=rp['hi'], partial_p=rp['p'], adds_value=excl(rp, sign)))
    prim = pd.DataFrame(prim)
    prim.insert(prim.columns.get_loc('p') + 1, 'p_holm', holm(prim.p.to_numpy()))
    prim.to_csv(OUT + f'primary_{which}.csv', index=False)
    # full correlation table (primary target)
    full, boots = [], {}
    for x, lab in {**OURS, **SECONDARY_OURS, **BASELINES}.items():
        r, bs = corr(ds, x, PRIMARY)
        boots[x] = bs
        full.append(dict(variable=lab, kind='ours' if x in OURS or x in SECONDARY_OURS else 'baseline', n=r['n'],
                         rho=r['rho'], ci_lo=r['lo'], ci_hi=r['hi'], p=r['p']))
    full = pd.DataFrame(full)
    full.to_csv(OUT + f'correlations_full_{which}.csv', index=False)
    # secondary targets: same tests (H1, H2, with partials)
    targets = {f'log_best_mp_{m}@{K}': f'log(best/most-popular) {m.upper() if m != "precision" else "P"}@{K}'
               for K in (10, 20) for m in METRICS if f'{m}@{K}' != 'ndcg@10'}
    targets.update({'log_best_random_ndcg@10': 'log(best/random) NDCG@10',
                    'log_mp_random_ndcg@10': 'log(most-popular/random) NDCG@10'})
    targets.update({f'log_{fm}_mp_ndcg@10': f'{fm} in place of best-of: log({fm}/most-popular) NDCG@10'
                    for fm in FIXED if f'log_{fm}_mp_ndcg@10' in ds})
    targets.update({c: 'best of family ' + c[len('log_family_'):-len('_mp_ndcg@10')] + ': log(model/most-popular) NDCG@10'
                    for c in ds if c.startswith('log_family_')})
    sec = []
    for t, tl in targets.items():
        for h, (x, sign) in HYP.items():
            r, _ = corr(ds, x, t)
            rp, _ = corr(ds, x, t, CONTROLS)
            sec.append(dict(target=tl, hypothesis=h, predictor=OURS[x], n=r['n'], rho=r['rho'], ci_lo=r['lo'],
                            ci_hi=r['hi'], p=r['p'], ci_excludes_0_predicted=excl(r, sign), partial_rho=rp['rho'],
                            partial_ci_lo=rp['lo'], partial_ci_hi=rp['hi']))
    for x in SECONDARY_OURS:            # raw RMSE_SC and the ratings variant, on the primary target
        sign = +1 if x.startswith('d_spec') else -1
        r, _ = corr(ds, x, PRIMARY)
        rp, _ = corr(ds, x, PRIMARY, CONTROLS)
        sec.append(dict(target='log(best/most-popular) NDCG@10 (primary target)', hypothesis='secondary predictor',
                        predictor=SECONDARY_OURS[x], n=r['n'], rho=r['rho'], ci_lo=r['lo'], ci_hi=r['hi'], p=r['p'],
                        ci_excludes_0_predicted=excl(r, sign), partial_rho=rp['rho'], partial_ci_lo=rp['lo'],
                        partial_ci_hi=rp['hi']))
    sec = pd.DataFrame(sec)
    sec.to_csv(OUT + f'secondary_{which}.csv', index=False)
    # |rho| differences: ours - baseline, paired bootstrap on the primary target (same rows: complete cases)
    dif = []
    for x in ['sc_rmse_norm_binary', 'd_spec_binary', 'sc_rmse_raw_binary']:
        for bl, blab in BASELINES.items():
            dd = ds[[x, bl, PRIMARY]].dropna()
            rx, bx = corr(dd, x, PRIMARY)
            rb, bb = corr(dd, bl, PRIMARY)
            dvec = np.abs(bx) - np.abs(bb)
            lo, hi = np.nanpercentile(dvec, [2.5, 97.5])
            dif.append(dict(ours={**OURS, **SECONDARY_OURS}[x], baseline=blab, n=len(dd), abs_rho_ours=abs(rx['rho']),
                            abs_rho_baseline=abs(rb['rho']), diff=abs(rx['rho']) - abs(rb['rho']), ci_lo=lo, ci_hi=hi))
    dif = pd.DataFrame(dif)
    dif.to_csv(OUT + f'rho_differences_{which}.csv', index=False)
    epochs_time(which)
    figure1(ds, prim, which)
    return prim, full, sec, dif


def epochs_time(which):
    insts = set_instances(which)
    runs = load_runs()
    runs = runs[runs.instance.isin(insts)]
    g = runs.groupby('model')
    t = pd.DataFrame({'family': [S.FAMILY[m] for m in g.groups], 'runs': g.size(),
                      'failed': g.status.agg(lambda s: (s != 'success').sum())}, index=list(g.groups))
    ok = runs[runs.status == 'success'].groupby('model')
    t['best_epoch_median'] = ok.best_epoch.median()
    t['epochs_run_median'] = ok.epochs_run.median()
    t['epochs_run_mean'] = ok.epochs_run.mean()
    t['share_reaching_100_epochs'] = ok.epochs_run.agg(lambda s: (s >= 100).mean())
    t['seconds_median'] = ok.seconds.median()
    t['seconds_mean'] = ok.seconds.mean()
    t['seconds_max'] = ok.seconds.max()
    t['gpu_hours_total'] = g.seconds.sum() / 3600
    t = t.reindex(Q.MODELS)
    t.to_csv(OUT + f'epochs_time_{which}.csv')


def figure1(ds, prim, which):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919',
                         'xtick.color': '#666666', 'ytick.color': '#666666', 'font.family': 'DejaVu Sans'})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, (_, r) in zip(axes, prim.iterrows()):
        x = [k for k, v in OURS.items() if v == r.predictor][0]
        d = ds[[x, PRIMARY]].dropna()
        ax.grid(True, color='#e5e5e5', linewidth=0.6, zorder=0)
        ax.axhline(0, color='#999999', linewidth=0.8, zorder=1)
        ax.scatter(d[x], d[PRIMARY], s=36, color='#257de0', edgecolor='white', linewidth=1.2, zorder=3)
        fig.canvas.draw()
        placed = []
        r_ = fig.canvas.get_renderer()
        offsets = [(4, 3), (4, -9), (-4, 3), (-4, -9), (4, 9), (4, -15), (-4, 9), (-4, -15), (6, 15), (6, -21)]
        short = {'Amazon_Grocery_and_Gourmet_Food': 'Amazon Grocery', 'Amazon_Movies_and_TV': 'Amazon Movies/TV'}
        area = ax.get_window_extent(r_)
        for name, row in d.sort_values(PRIMARY, ascending=False).iterrows():
            name = short.get(name, name)
            for dx, dy in offsets:
                t = ax.annotate(name, (row[x], row[PRIMARY]), xytext=(dx, dy), textcoords='offset points',
                                fontsize=6.5, color='#666666', zorder=4, ha='left' if dx > 0 else 'right')
                bb = t.get_window_extent(r_).expanded(1.02, 1.1)
                inside = bb.x0 >= area.x0 and bb.x1 <= area.x1 and bb.y0 >= area.y0 and bb.y1 <= area.y1
                if inside and not any(bb.overlaps(p) for p in placed):
                    placed.append(bb)
                    break
                t.remove()
            else:
                t = ax.annotate(name, (row[x], row[PRIMARY]), xytext=(4, 3), textcoords='offset points',
                                fontsize=6.5, color='#666666', zorder=4)
        ax.set_xlabel(r.predictor)
        ax.set_title(f"{r.hypothesis}: Spearman {r.rho:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}], "
                     f"Holm p = {r.p_holm:.3f}", fontsize=9, color='#191919', loc='left')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('log(best NDCG@10 / most-popular NDCG@10)\nmean over seeds')
    fig.suptitle(f'Figure 1. Predictors vs gain over most-popular ({len(ds)} datasets, '
                 f'{dict(main="main", extended="main + additions", followup="main + both extensions", new3="second extension only", add7="first additions only", arm1="arm 1, full size", sub14="arm 1 datasets at 400k", sub14m="arm 1 datasets at 400k, arm 1 model set")[which]})', x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT + f'figure1_{which}.{ext}', dpi=200)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['table', 'stats'])
    ap.add_argument('--set', default='main', choices=['main', 'extended', 'followup', 'new3', 'add7', 'arm1', 'sub14', 'sub14m'])
    a = ap.parse_args()
    if a.stage == 'table':
        table(a.set)
    else:
        pd.set_option('display.width', 250)
        prim, full, sec, dif = run_stats(a.set)
        for t in (prim, full, sec, dif):
            print(t.round(3).to_string(index=False), '\n')
