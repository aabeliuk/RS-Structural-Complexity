"""
Experiment 3, H9 (EXP3_DESIGN.md; reference decision of 2026-12-09).
Target(q) = log(EASE NDCG@10(q) / most-popular NDCG@10(q)) on the unchanged test set, most-popular recomputed
for the rewired training file; q = 0 = the main-study EASE run of the seed-0 instance. Sensitivity: the
q = 0 reference at every level.
H9: per dataset, Spearman between normalised RMSE_SC and the target over the 6 levels; mean over the 20
datasets, bootstrap 95% CI (2,000, seed 0); supported if the CI lies below zero. Holm over H7, H8, H9
(two-sided one-sample t tests of the per-dataset rhos).
Secondary (exploratory): the same for the other predictors; paired difference rho(normalised RMSE_SC) -
rho(SVD RMSE); the target itself against q; other metrics and cutoffs; LightGCN at q in {0, 0.5, 1}.
"""
import glob
import json

import numpy as np
import pandas as pd
from scipy import stats

import exp3_report as R

MET = ['precision@10', 'recall@10', 'ndcg@10', 'mrr@10', 'precision@20', 'recall@20', 'ndcg@20', 'mrr@20']


def load(model):
    rows = []
    for f in glob.glob(f'results/exp3/runs/*__{model}.json'):
        j = json.load(open(f))
        rows.append(dict(dataset=j['dataset'], q=float(j['q']), **{m: j[f'test_{m}'] for m in MET}))
    for f in glob.glob(f'results/exp1_study/runs/*__b400k_s0__{model}.json'):
        j = json.load(open(f))
        d = j['instance'].split('__')[0]
        if d in R.DS:
            rows.append(dict(dataset=d, q=0.0, **{m: j[f'test_{m}'] for m in MET}))
    return pd.DataFrame(rows)


def refs():
    rows = []
    from exp1_study import refs as R_
    import pickle
    for d in R.DS:
        lv = json.load(open(f'results/exp3/{d}.json'))['levels']
        sp = pickle.load(open(f'results/exp1_study/splits/{d}__b400k_s0.pkl', 'rb'))
        for q, v in lv.items():
            tr = pd.read_pickle(f'results/exp3/rewired/{d}__q{q if q not in ("0", "1") else q}.pkl')
            r10, r20 = R_(tr, sp['valid'], sp['test'], sp['items'], 10), R_(tr, sp['valid'], sp['test'], sp['items'], 20)
            rows.append(dict(dataset=d, q=float(q), **{f'mp_{m}': {**r10, **r20}[f'mostpop_test_{m}'] for m in MET},
                             **{k: v[k] for k in R.PRED}))
    return pd.DataFrame(rows)


def boot(v):
    v = np.asarray(v, float)
    m = v[np.random.RandomState(0).randint(0, len(v), size=(2000, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    P = refs()
    P.to_csv('results/exp3/refs_and_predictors.csv', index=False)
    E = load('EASE').merge(P, on=['dataset', 'q'])
    assert len(E) == 120, len(E)
    q0 = E[E.q == 0].set_index('dataset')
    for m in MET:
        E[f't_{m}'] = np.log(E[m] / E[f'mp_{m}'])
        E[f't0_{m}'] = np.log(E[m] / E.dataset.map(q0[f'mp_{m}']))
    rho = lambda col, tgt: E.groupby('dataset').apply(lambda x: stats.spearmanr(x[col], x[tgt])[0])
    print('EXPERIMENT 3, H9 (EASE; most-popular recomputed for each rewired file).\n')
    tq = E.groupby('dataset').apply(lambda x: stats.spearmanr(x.q, x['t_ndcg@10'])[0])
    a, lo, hi = boot(tq)
    print(f'Target vs q (does the gain over most-popular fall with rewiring?): mean rho {a:+.3f} [{lo:+.3f}, {hi:+.3f}]; '
          f'negative on {(tq < 0).sum()} of 20\n')
    h9 = rho('sc_rmse_norm', 't_ndcg@10')
    m9, l9, u9 = boot(h9)
    p9 = stats.ttest_1samp(h9, 0).pvalue
    h78 = pd.read_csv('results/exp3/H7_H8.csv').set_index('test')
    ps = np.array([h78.loc['H7', 'p'], h78.loc['H8', 'p'], p9])
    o = np.argsort(ps); adj = np.empty(3); run = 0
    for rk, i in enumerate(o):
        run = max(run, min(1, (3 - rk) * ps[i])); adj[i] = run
    prim = pd.DataFrame([
        dict(test='H7', statistic='mean rho(q, normalised RMSE_SC)', estimate=h78.loc['H7', 'mean_rho_q'], ci_lo=h78.loc['H7', 'ci_lo'],
             ci_hi=h78.loc['H7', 'ci_hi'], p=ps[0], p_holm=adj[0], supported=bool(h78.loc['H7', 'ci_lo'] > 0 or h78.loc['H7', 'ci_hi'] < 0)),
        dict(test='H8', statistic='mean rho(q, d_spec)', estimate=h78.loc['H8', 'mean_rho_q'], ci_lo=h78.loc['H8', 'ci_lo'],
             ci_hi=h78.loc['H8', 'ci_hi'], p=ps[1], p_holm=adj[1], supported=bool(h78.loc['H8', 'ci_lo'] > 0 or h78.loc['H8', 'ci_hi'] < 0)),
        dict(test='H9', statistic='mean rho(normalised RMSE_SC, target)', estimate=m9, ci_lo=l9, ci_hi=u9, p=p9, p_holm=adj[2],
             supported=bool(u9 < 0))])
    print('PRIMARY (Holm over the three)\n')
    print(prim.to_markdown(index=False, floatfmt='.4f'))
    print(f'H9 per dataset: negative on {(h9 < 0).sum()}, positive on {(h9 > 0).sum()} of 20\n')
    rows = []
    for k, (lab, *_) in R.PRED.items():
        for tag, tgt in [('recomputed reference', 't_ndcg@10'), ('q = 0 reference (sensitivity)', 't0_ndcg@10')]:
            r = rho(k, tgt)
            a, lo, hi = boot(r)
            rows.append(dict(predictor=lab, reference=tag, mean_rho_with_target=a, ci_lo=lo, ci_hi=hi, neg=int((r < 0).sum()), pos=int((r > 0).sum())))
    print('Within-dataset tracking of the target, all predictors (H9 row = normalised RMSE_SC, recomputed reference)\n')
    print(pd.DataFrame(rows).to_markdown(index=False, floatfmt='.3f'))
    dd = rho('sc_rmse_norm', 't_ndcg@10') - rho('svd_rmse', 't_ndcg@10')
    a, lo, hi = boot(dd)
    print(f'\nPaired: rho(normalised RMSE_SC, target) - rho(SVD RMSE, target) = {a:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    print('\nOther metrics and cutoffs, normalised RMSE_SC (recomputed reference):')
    for m in MET:
        a, lo, hi = boot(rho('sc_rmse_norm', f't_{m}'))
        print(f'  {m}: {a:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    L = load('LightGCN').merge(P, on=['dataset', 'q'])
    L['t'] = np.log(L['ndcg@10'] / L['mp_ndcg@10'])
    print(f'\nLightGCN (q in {{0, 0.5, 1}}, {L.dataset.nunique()} datasets): ')
    for k in ['sc_rmse_norm', 'd_spec', 'svd_rmse']:
        r = L.groupby('dataset').apply(lambda x: stats.spearmanr(x[k], x.t)[0])
        a, lo, hi = boot(r)
        print(f'  rho({k}, target) mean {a:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    r = L.groupby('dataset').apply(lambda x: stats.spearmanr(x.q, x.t)[0]); a, lo, hi = boot(r)
    print(f'  target vs q: {a:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    print('\nTarget per dataset and q (EASE, recomputed reference):\n')
    print(E.pivot(index='dataset', columns='q', values='t_ndcg@10').round(3).to_markdown())
    prim.to_csv('results/exp3/H7_H8_H9.csv', index=False)
    E.to_csv('results/exp3/ease_targets.csv', index=False)


if __name__ == '__main__':
    main()
