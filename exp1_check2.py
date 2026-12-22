"""
Experiment 1 follow-up checks, from existing results only (RS_Benchmark is read, not
modified). Outputs: results/exp1_check/followup_*.csv and a printed report.

1  Confounds. Per dataset-sample (dataset_sampled_100k/<dataset>_sample<k>/*.inter):
   n_users, n_items, mean / median interactions per user, mean test items per user
   under RecBole's per-user 80/10/10 split (dataset.py _calcu_split_ids), item-popularity
   Gini and normalised entropy. Spearman with RMSE_SC, d_spec and P/NDCG/MRR/R@10, and
   partial Spearman of RMSE_SC and d_spec with performance controlling for (a) mean
   interactions per user, (b) that plus sparsity. Version 2 (best of models, one point
   per dataset) and version 3-LightGCN.
2  RMSE_SC resolution: SD across the 3 samples, ICC, SD inside the 0.69-0.72 cluster,
   version-2 correlations inside the cluster and without datasets below 0.68.
4  CDAE vs LightGCN absolute NDCG@10 per dataset.
5  Regimes by median split of RMSE_SC and d_spec over the 27 datasets (version 2
   values); winners by NDCG@10; the paper's counts and odds ratios, leave-one-dataset-out
   ranges, and the effect of moving each median by one dataset.
"""

import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, rankdata, spearmanr

from exp1_statistics import icc1

OUT = 'results/exp1_check/'
SRC = 'RS_Benchmark/results_100k/'
PERF = {'precision@10': 'P@10', 'ndcg@10': 'NDCG@10', 'mrr@10': 'MRR@10', 'recall@10': 'R@10'}
OURS = {'rmse': 'RMSE_SC', 'spectral_distance': 'd_spec'}


def recbole_test_count(n, ratios=(0.8, 0.1, 0.1)):
    """Number of test rows RecBole's split_by_ratio gives a user with n interactions."""
    cnt = [int(r * n) for r in ratios]
    cnt[0] = n - sum(cnt[1:])
    for i in range(1, len(ratios)):
        if cnt[0] <= 1:
            break
        if 0 < ratios[-i] * n < 1:
            cnt[-i] += 1
            cnt[0] -= 1
    return cnt[-1]


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def sample_stats():
    rows = []
    for d in sorted(glob.glob('dataset_sampled_100k/*_sample*')):
        name = os.path.basename(d)
        ds, k = name.rsplit('_sample', 1)
        df = pd.read_csv(glob.glob(os.path.join(d, '*.inter'))[0], sep='\t')
        df.columns = [c.split(':')[0] for c in df.columns]
        per_user = df.groupby('user_id').size()
        pop = df.groupby('item_id').size().to_numpy()
        p = pop / pop.sum()
        rows.append(dict(dataset=ds, Sample=int(k), n_users=len(per_user), n_items=len(pop),
                         mean_inter_per_user=per_user.mean(), median_inter_per_user=per_user.median(),
                         mean_test_items_per_user=np.mean([recbole_test_count(n) for n in per_user]),
                         gini_item_pop=gini(pop), entropy_item_pop=float(-(p * np.log(p)).sum() / np.log(len(p)))))
    return pd.DataFrame(rows)


def partial_multi(x, y, Z):
    """Spearman of x and y after removing the rank-linear effect of the columns of Z."""
    rx, ry = rankdata(x), rankdata(y)
    R = np.column_stack([np.ones(len(x))] + [rankdata(z) for z in Z.T])
    res = lambda a: a - R @ np.linalg.lstsq(R, a, rcond=None)[0]
    return np.corrcoef(res(rx), res(ry))[0, 1]


def boot_partial(df, x, y, zs, rng, n_boot=2000):
    vals = []
    n = len(df)
    for _ in range(n_boot):
        s = df.iloc[rng.integers(0, n, n)]
        if all(s[c].nunique() > 2 for c in [x, y] + zs):
            vals.append(partial_multi(s[x].values, s[y].values, s[zs].values))
    return np.nanpercentile(vals, [2.5, 97.5])


def main():
    rng = np.random.default_rng(42)
    pd.set_option('display.width', 250)
    agg = pd.read_csv(SRC + 'aggregated_best_metrics_100k.csv')
    models = pd.concat([pd.read_csv(f).assign(dataset=os.path.basename(f)[11:-14])
                        for f in glob.glob(SRC + 'final_test_*_benchmark.csv')], ignore_index=True)
    models.columns = models.columns.str.strip()

    # ---------------- 1. confounds
    st = sample_stats()
    st.to_csv(OUT + 'followup_sample_stats.csv', index=False)
    inst = agg.merge(st, on=['dataset', 'Sample'], how='left')
    stats = ['n_users', 'n_items', 'mean_inter_per_user', 'median_inter_per_user', 'mean_test_items_per_user',
             'gini_item_pop', 'entropy_item_pop']
    v2 = inst.groupby('dataset')[stats + list(OURS) + list(PERF) + ['sparsity']].mean()
    lg = models[models.Model == 'LightGCN'].groupby('dataset')[list(PERF)].mean()
    v3 = v2.drop(columns=list(PERF)).join(lg, how='inner')
    rows, prow = [], []
    for vname, V in [('2 best of models', v2), ('3 LightGCN', v3)]:
        for s in stats:
            for t in list(OURS) + list(PERF):
                r, p = spearmanr(V[s], V[t])
                rows.append(dict(version=vname, variable=s, against=OURS.get(t, PERF.get(t)), rho=r, p=p, n=len(V)))
        for o in OURS:
            for t in PERF:
                r0 = spearmanr(V[o], V[t])[0]
                for cname, zs in [('a: mean inter/user', ['mean_inter_per_user']),
                                  ('b: + sparsity', ['mean_inter_per_user', 'sparsity'])]:
                    pr = partial_multi(V[o].values, V[t].values, V[zs].values)
                    lo, hi = boot_partial(V, o, t, zs, rng)
                    prow.append(dict(version=vname, metric=OURS[o], target=PERF[t], rho=r0, control=cname,
                                     partial_rho=pr, ci_low=lo, ci_high=hi, n=len(V)))
    conf = pd.DataFrame(rows)
    part = pd.DataFrame(prow)
    conf.to_csv(OUT + 'followup_confounds_spearman.csv', index=False)
    part.to_csv(OUT + 'followup_confounds_partial.csv', index=False)
    for vname in ['2 best of models', '3 LightGCN']:
        c = conf[conf.version == vname]
        print(f"1. Spearman of sample properties, version {vname} (n = {c.n.iloc[0]})\n" +
              c.assign(cell=[f"{r:+.2f}" + ('*' if p < 0.05 else '') for r, p in zip(c.rho, c.p)])
              .pivot(index='variable', columns='against', values='cell')[list(OURS.values()) + list(PERF.values())]
              .to_string() + '\n')
        q = part[part.version == vname]
        print(f"1. Partial Spearman, version {vname}\n" + q.assign(
            cell=[f"{r:+.2f} [{a:+.2f},{b:+.2f}]" for r, a, b in zip(q.partial_rho, q.ci_low, q.ci_high)],
            raw=[f"{r:+.2f}" for r in q.rho]).pivot_table(index=['metric', 'target', 'raw'], columns='control',
                                                          values='cell', aggfunc='first').to_string() + '\n')

    # ---------------- 2. RMSE_SC resolution
    sd = agg.groupby('dataset').rmse.agg(['mean', 'std', 'min', 'max']).sort_values('mean')
    sd.to_csv(OUT + 'followup_rmse_sc_by_dataset.csv')
    icc = icc1(agg.rmse.values, agg.dataset.values)
    cluster = sd[(sd['mean'] >= 0.69) & (sd['mean'] <= 0.72)]
    print(f"2. RMSE_SC: SD across the 3 samples of a dataset: median {sd['std'].median():.4f}, "
          f"max {sd['std'].max():.4f}; ICC = {icc:.3f}; range of dataset means {sd['mean'].min():.3f}-{sd['mean'].max():.3f}")
    print(f"   cluster 0.69-0.72: {len(cluster)} datasets, SD of dataset means inside {cluster['mean'].std():.4f} "
          f"(within-dataset SD median {cluster['std'].median():.4f})")
    rows = []
    for sub, ds in [('all 27', sd.index), ('inside 0.69-0.72', cluster.index),
                    ('excluding RMSE_SC < 0.68', sd.index[sd['mean'] >= 0.68])]:
        V = v2.loc[ds]
        for o in OURS:
            for t in PERF:
                r, p = spearmanr(V[o], V[t])
                rows.append(dict(subset=sub, n=len(V), metric=OURS[o], target=PERF[t], rho=r, p=p))
    res = pd.DataFrame(rows)
    res.to_csv(OUT + 'followup_rmse_sc_subsets.csv', index=False)
    print(res.assign(cell=[f"{r:+.2f} (p={p:.2g})" for r, p in zip(res.rho, res.p)])
          .pivot_table(index=['metric', 'target'], columns=['subset', 'n'], values='cell', aggfunc='first').to_string())
    print('   datasets below 0.68: ' + ', '.join(f"{k} {v:.3f}" for k, v in sd['mean'][sd['mean'] < 0.68].items()) + '\n')

    # ---------------- 4. CDAE vs LightGCN
    m = models[models.Model.isin(['CDAE', 'LightGCN'])].groupby(['dataset', 'Model'])['ndcg@10'].mean().unstack()
    m['best_of_models'] = agg.groupby('dataset')['ndcg@10'].mean()
    m['CDAE/LightGCN'] = m.CDAE / m.LightGCN
    m.to_csv(OUT + 'followup_cdae_vs_lightgcn.csv')
    print('4. NDCG@10 (mean of samples): CDAE vs LightGCN\n' + m.round(4).sort_values('CDAE/LightGCN').to_string())
    print(f"   CDAE below LightGCN on {(m.CDAE < m.LightGCN).sum()} of {m.CDAE.notna().sum()} datasets; "
          f"median ratio {m['CDAE/LightGCN'].median():.2f}\n")

    # ---------------- 5. regimes
    win = models.loc[models.groupby(['dataset', 'Sample'])['ndcg@10'].idxmax(), ['dataset', 'Sample', 'Model']]
    ran = models.groupby(['dataset', 'Model']).size().unstack().notna()
    per = v2[['rmse', 'spectral_distance', 'ndcg@10']].copy()
    variants = {
        'winner = best on mean NDCG@10 over samples':
            models.groupby(['dataset', 'Model'])['ndcg@10'].mean().unstack().idxmax(axis=1),
        'winner = majority of samples': win.groupby('dataset').Model.agg(lambda s: s.value_counts().idxmax()),
    }

    def regimes(P, r_thr, d_thr, strict_low=False, high_ge=True):
        low_r = P.rmse < r_thr if strict_low else P.rmse <= r_thr
        high_d = P.spectral_distance >= d_thr if high_ge else P.spectral_distance > d_thr
        return pd.Series(np.select([low_r & high_d, ~low_r & ~high_d, ~low_r & high_d, low_r & ~high_d],
                                   [1, 2, 3, 4]), index=P.index)

    def claims(P, W, reg, R):
        out = {}
        for k in (1, 2, 3, 4):
            out[f'n_regime{k}'] = int((reg == k).sum())
        w = W.reindex(P.index)
        in1, in2 = reg == 1, reg == 2
        a = w.isin(['NeuMF', 'DMF'])
        out['r1_NeuMF'] = int((a & in1 & (w == 'NeuMF')).sum()); out['r1_DMF'] = int((in1 & (w == 'DMF')).sum())
        out['r1_NeuMF_DMF_elsewhere'] = int((a & ~in1).sum())
        tab = [[int((a & in1).sum()), int((~a & in1).sum())], [int((a & ~in1).sum()), int((~a & ~in1).sum())]]
        out['r1_OR'], out['r1_p'] = fisher_exact(tab, alternative='greater')
        ran1 = R[['NeuMF', 'DMF']].any(axis=1).reindex(P.index)
        tab = [[int((a & in1 & ran1).sum()), int((~a & in1 & ran1).sum())],
               [int((a & ~in1 & ran1).sum()), int((~a & ~in1 & ran1).sum())]]
        out['r1_OR_ran'], out['r1_p_ran'] = fisher_exact(tab, alternative='greater')
        out['r1_ran_in'] = int((in1 & ran1).sum()); out['r1_ran_out'] = int((~in1 & ran1).sum())
        b = w.isin(['RecVAE', 'MultiDAE'])
        out['r2_RecVAE_MultiDAE'] = int((b & in2).sum()); out['r2_RecVAE_MultiDAE_elsewhere'] = int((b & ~in2).sum())
        tab = [[int((b & in2).sum()), int((~b & in2).sum())], [int((b & ~in2).sum()), int((~b & ~in2).sum())]]
        out['r2_OR'], out['r2_p'] = fisher_exact(tab, alternative='greater')
        ran2 = R[['RecVAE', 'MultiDAE']].any(axis=1).reindex(P.index)
        tab = [[int((b & in2 & ran2).sum()), int((~b & in2 & ran2).sum())],
               [int((b & ~in2 & ran2).sum()), int((~b & ~in2 & ran2).sum())]]
        out['r2_OR_ran'], out['r2_p_ran'] = fisher_exact(tab, alternative='greater')
        out['r2_ran_in'] = int((in2 & ran2).sum()); out['r2_ran_out'] = int((~in2 & ran2).sum())
        out['r2_LightGCN_DGCF'] = int((w.isin(['LightGCN', 'DGCF']) & in2).sum())
        out['r4_LightGCN'] = int(((w == 'LightGCN') & (reg == 4)).sum()); out['r4_FISM'] = int(((w == 'FISM') & (reg == 4)).sum())
        out['mean_ndcg_r1'] = P['ndcg@10'][in1].mean(); out['mean_ndcg_r2'] = P['ndcg@10'][in2].mean()
        return out

    rows = []
    for wname, W in variants.items():
        for strict in (False, True):
            for ge in (False, True):
                reg = regimes(per, per.rmse.median(), per.spectral_distance.median(), strict, ge)
                rows.append(dict(winner=wname, low_rmse='< median' if strict else '<= median',
                                 high_dspec='>= median' if ge else '> median', **claims(per, W, reg, ran)))
    rep = pd.DataFrame(rows)
    rep.to_csv(OUT + 'followup_regimes_reproduce.csv', index=False)
    print('5. Regime claims under each convention\n' + rep.T.to_string() + '\n')

    # pick the convention that reproduces the paper's counts
    target = dict(n_regime1=10, n_regime2=10, n_regime4=3, r1_NeuMF=7, r1_DMF=1, r1_NeuMF_DMF_elsewhere=2,
                  r2_RecVAE_MultiDAE=5, r2_RecVAE_MultiDAE_elsewhere=2, r2_LightGCN_DGCF=4, r4_LightGCN=2, r4_FISM=1)
    score = rep.apply(lambda r: sum(r[k] == v for k, v in target.items()), axis=1)
    rep['claims_matched'] = score
    rep.to_csv(OUT + 'followup_regimes_reproduce.csv', index=False)
    print('claims matched (of %d) per convention: ' % len(target) + ', '.join(
        f"{r.winner.split('= ')[1]} / low {r.low_rmse} / high {r.high_dspec}: {r.claims_matched}" for _, r in rep.iterrows()))
    full = rep[score == len(target)]
    conv = (full if len(full) else rep.loc[[score.idxmax()]]).iloc[0]
    if not len(full):
        miss = {k: (conv[k], v) for k, v in target.items() if conv[k] != v}
        print(f"No convention reproduces every claim; closest ({conv.claims_matched}/{len(target)}) differs in "
              f"(ours, paper): {miss}. Odds-ratio p values are one-sided Fisher (paper's regime-2 p = 0.043 is one-sided).")
    W = variants[conv.winner]
    strict = conv.low_rmse == '< median'
    ge = conv.high_dspec == '>= median'
    print(f"Reproduced with: {conv.winner}, low RMSE_SC {conv.low_rmse}, high d_spec {conv.high_dspec}, "
          f"medians over the 27 dataset means.\n")

    # leave one dataset out (medians recomputed on the remaining 26)
    lodo = []
    for drop in per.index:
        P = per.drop(drop)
        reg = regimes(P, P.rmse.median(), P.spectral_distance.median(), strict, ge)
        lodo.append(dict(dropped=drop, **claims(P, W, reg, ran)))
    lodo = pd.DataFrame(lodo)
    lodo.to_csv(OUT + 'followup_regimes_lodo.csv', index=False)
    print('5. Leave-one-dataset-out (medians recomputed):')
    for c in ['r1_OR', 'r1_p', 'r1_OR_ran', 'r2_OR', 'r2_p', 'r2_OR_ran']:
        v = lodo[c].replace(np.inf, np.nan)
        print(f"   {c}: min {lodo[c].min():.3g}, median {lodo[c].median():.3g}, max {lodo[c].max():.3g}"
              + (f"  (infinite in {int(np.isinf(lodo[c]).sum())})" if np.isinf(lodo[c]).any() else ''))
    # median moved by one dataset
    sr, sdp = np.sort(per.rmse.values), np.sort(per.spectral_distance.values)
    mid = len(per) // 2
    shift = []
    for dr in (-1, 0, 1):
        for dd in (-1, 0, 1):
            reg = regimes(per, sr[mid + dr], sdp[mid + dd], strict, ge)
            shift.append(dict(rmse_threshold_shift=dr, dspec_threshold_shift=dd, **claims(per, W, reg, ran)))
    shift = pd.DataFrame(shift)
    shift.to_csv(OUT + 'followup_regimes_median_shift.csv', index=False)
    cols = ['rmse_threshold_shift', 'dspec_threshold_shift', 'n_regime1', 'n_regime2', 'n_regime3', 'n_regime4',
            'r1_NeuMF', 'r1_DMF', 'r1_NeuMF_DMF_elsewhere', 'r1_OR', 'r1_p', 'r2_RecVAE_MultiDAE',
            'r2_RecVAE_MultiDAE_elsewhere', 'r2_OR', 'r2_p', 'r2_LightGCN_DGCF', 'r4_LightGCN', 'r4_FISM']
    print('\n5. Medians moved by one dataset (threshold = the next lower / higher sorted value)\n'
          + shift[cols].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
