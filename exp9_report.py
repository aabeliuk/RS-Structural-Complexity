"""
Experiment 9 report (EXP9_DESIGN.md 7bbf06f, amendments 1 8b31be7 and 2 6dbe915).
  python exp9_report.py stage1           Stage 1 (20 main): variant comparison and the freeze rule
  python exp9_report.py final <variant> <method>   full report with the frozen variant (e.g. off correction_only)
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import exp1_study_analysis as A
import exp5

RUNS = 'results/exp9/runs/'
MAIN, ADDED = list(exp5.MAIN), list(exp5.ADDED)
ORDER = ['10', '20', '50', '100', '200', '500', '1000', '2000', 'full']
UNDEF = 'undefined (all candidates tied)'
NAMES = {'puresvd': '(a) PureSVD', 'uncorrected': '(b) uncorrected', 'corrected': '(c) corrected',
         'correction_only': '(d) correction-only', 'holdout_bilinear': '(e) hold-out bilinear'}
NO_FULL = {'puresvd', 'uncorrected'}  # amendment 2: not computed at full rank (all candidates tied)
KMAX = {}                             # dataset -> label of k_max (amendment 2)


def load():
    rows = []
    for ds in MAIN + ADDED:
        for v in ['puresvd', 'off', 'on']:
            p = RUNS + f'{ds}__{v}.json'
            if not os.path.exists(p):
                continue
            j = json.load(open(p))
            KMAX[ds] = str(j['k_max'])
            for key, x in j['metrics'].items():
                m, k = key.split('|')
                assert not (m in NO_FULL and k == 'full')
                for split, vals in x.items():
                    und = bool(vals['undefined'])
                    rows.append(dict(dataset=ds, variant='none' if v == 'puresvd' else v, method=m, k=k, split=split,
                                     undefined=und, tied_share=vals['tied_share'],
                                     **{q: (np.nan if und else vals[q]) for q in ('ndcg@10', 'recall@10', 'ndcg@20')}))
    L = pd.DataFrame(rows)
    L['k'] = pd.Categorical(L.k, ORDER, ordered=True)
    return L


def picks(L):
    """Per (dataset, variant, method): best k (validation NDCG@10 over the defined cells incl. full rank for (c)-(e),
    ties -> smaller k) and k_max; test values."""
    out = []
    for (ds, v, m), g in L.groupby(['dataset', 'variant', 'method'], observed=True):
        LARGEST = KMAX[ds]
        va = g[(g.split == 'valid') & g['ndcg@10'].notna()].sort_values('k')
        te = g[g.split == 'test'].set_index('k')
        kb = va.loc[va['ndcg@10'].idxmax(), 'k'] if len(va) else None
        r = dict(dataset=ds, variant=v, method=m, best_k=kb, k_max=LARGEST, valid_best=va['ndcg@10'].max(),
                 test_best=te.loc[kb, 'ndcg@10'], valid_largest=g[g.split == 'valid'].set_index('k').loc[LARGEST, 'ndcg@10'],
                 test_largest=te.loc[LARGEST, 'ndcg@10'])
        for q in ('recall@10', 'ndcg@20'):
            r[f'test_best_{q}'] = te.loc[kb, q]; r[f'test_largest_{q}'] = te.loc[LARGEST, q]
        out.append(r)
    return pd.DataFrame(out)


def stored():
    t = pd.read_csv(A.OUT + 'instance_table_followup.csv').set_index('instance')
    rows = []
    for ds in MAIN + ADDED:
        inst = f'{ds}__b400k_s0'
        g = lambda m: json.load(open(f'results/exp1_study/runs/{inst}__{m}.json')).get('test_ndcg@10')
        sec = json.load(open(f'results/exp1_study/runs/{inst}__EASE.json')).get('seconds')
        rows.append(dict(dataset=ds, EASE=g('EASE'), ItemKNN=g('ItemKNN'), best15=t.loc[inst, 'best_test_ndcg@10'],
                         best15_model=t.loc[inst, 'best_model'], MostPop=t.loc[inst, 'mostpop_test_ndcg@10'], EASE_seconds=sec))
    return pd.DataFrame(rows).set_index('dataset')


def boot(v):
    v = np.asarray(v, float)
    m = v[np.random.RandomState(0).randint(0, len(v), size=(2000, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def signflip(v):
    v = np.asarray(v, float)
    obs = v.mean()
    if len(v) > 20:                       # exact enumeration only for <= 20 datasets; else 200,000 random flips (seed 0)
        s = np.random.RandomState(0).choice([-1, 1], size=(200000, len(v)))
        return float(((s * v).mean(1) >= obs - 1e-12).mean())
    means = np.array([(np.array(s) * v).mean() for s in itertools.product([1, -1], repeat=len(v))])
    return float((means >= obs - 1e-12).mean())


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def curves(L, ds_sets, variants):
    rows = []
    for sl, ds in ds_sets:
        x = L[(L.split == 'test') & L.dataset.isin(ds) & (L.k != 'full')]
        for (v, m), g in x.groupby(['variant', 'method'], observed=True):
            if v not in variants:
                continue
            c = g.groupby('k', observed=True)['ndcg@10'].agg(['mean', 'count'])
            row = {'datasets': sl, 'method': NAMES[m] + ('' if v == 'none' else f' [reloc {v}]')}
            for k in ORDER[:-1]:
                row[k] = f"{c.loc[k, 'mean']:.4f} (n={int(c.loc[k, 'count'])})" if k in c.index and c.loc[k, 'count'] else ''
            rows.append(row)
    return pd.DataFrame(rows)


def full_table(L, variants):
    """Amendment 2: full rank, descriptive, datasets with min(n, m) <= 6000; methods as rows, datasets as columns.
    Relocation off: U S V' = M^P is zero on every candidate, so (c) and (d) rank identically -> one row (asserted).
    Relocation on: M^P = 1 on the relocated cells, which are candidates, so (c) = (d) + 1 there -> separate rows."""
    x = L[(L.k == 'full') & (L.split == 'test') & L.variant.isin(variants)]
    W = x.pivot_table(index=['variant', 'method'], columns='dataset', values='ndcg@10', dropna=False)
    rows = []
    for v in variants:
        if v not in W.index.get_level_values(0):
            continue
        c, d, e = W.loc[(v, 'corrected')], W.loc[(v, 'correction_only')], W.loc[(v, 'holdout_bilinear')]
        if v == 'off':
            assert ((c - d).abs() < 1e-12).all(), 'relocation off: (c) and (d) differ at full rank'
            rows.append({'row': '(c) = (d) corrected / correction-only, relocation off', **d.round(4).to_dict()})
        else:
            rows.append({'row': f'(c) corrected, relocation {v} (relocated cells score +1)', **c.round(4).to_dict()})
            rows.append({'row': f'(d) correction-only, relocation {v}', **d.round(4).to_dict()})
        rows.append({'row': f'(e) hold-out bilinear, relocation {v}', **e.round(4).to_dict()})
    rows.append({'row': '(a) PureSVD, (b) uncorrected', **{ds: UNDEF for ds in W.columns}})
    return pd.DataFrame(rows)


def undefined_cells(L):
    u = L[L.undefined]
    return 'none' if u.empty else ', '.join(sorted({f'{r.dataset} {r.variant} {r.method} k={r.k} {r.split} ({r.tied_share:.1%})' for r in u.itertuples()}))


def stage1():
    L = load()
    L = L[L.dataset.isin(MAIN)]
    done = sorted(L.dataset.unique())
    print(f'# Experiment 9, Stage 1 (exploratory, 20 main datasets): {len(done)} datasets loaded\n')
    P = picks(L)
    print('## Freeze rule (fixed in EXP9_DESIGN.md): mean validation NDCG@10 at the largest k over the 20 datasets\n')
    rows = []
    for v in ['off', 'on']:
        for m in ['correction_only', 'holdout_bilinear']:
            x = P[(P.variant == v) & (P.method == m)]
            rows.append(dict(candidate=f'relocation {v}, {NAMES[m]}', n=len(x), valid_largest=x.valid_largest.mean(),
                             test_largest=x.test_largest.mean(), valid_best=x.valid_best.mean(), test_best=x.test_best.mean()))
    C = pd.DataFrame(rows)
    print(C.to_markdown(index=False, floatfmt='.5f'))
    best = C.loc[C.valid_largest.idxmax()]
    prim = C[C.candidate == f"relocation off, {NAMES['correction_only']}"].iloc[0]
    rel = best.valid_largest / prim.valid_largest - 1
    frozen = prim.candidate if rel <= 0.01 else best.candidate
    print(f'\nHighest: {best.candidate} ({best.valid_largest:.5f}); relative to relocation-off (d) ({prim.valid_largest:.5f}): '
          f'{rel:+.2%}. Rule: within 1% -> primary. FROZEN: {frozen}\n')
    print('## Mean test NDCG@10 against k (20 main; grid values below min(n, m); n = datasets with that k)\n')
    print(curves(L, [('20 main', MAIN)], ['none', 'off', 'on']).to_markdown(index=False))
    print('\n## Full rank (descriptive; datasets with min(n, m) <= 6000), test NDCG@10\n')
    print('Relocation off: U S V\' = M^P is zero on every candidate, so (c) and (d) rank the candidates identically (one row). '
          'Relocation on: M^P = 1 on the relocated cells, which are candidates, so (c) = (d) + 1 there (separate rows).\n')
    print(full_table(L, ['off', 'on']).to_markdown(index=False, floatfmt='.4f'))
    print('\nUndefined cells (> 1% of users with all candidate scores tied): ' + undefined_cells(L))
    S = stored()
    print('\n## Per dataset (test NDCG@10 at the best k by validation, @k | at k_max)\n')
    rows = []
    for ds in done:
        r = {'dataset': ds}
        for v, m in [('none', 'puresvd'), ('off', 'uncorrected'), ('off', 'corrected'), ('off', 'correction_only'),
                     ('off', 'holdout_bilinear'), ('on', 'uncorrected'), ('on', 'corrected'), ('on', 'correction_only'),
                     ('on', 'holdout_bilinear')]:
            x = P[(P.dataset == ds) & (P.variant == v) & (P.method == m)]
            if len(x):
                x = x.iloc[0]
                r[f"{NAMES[m][:3]}{'' if v == 'none' else ' reloc ' + v}"] = f'{x.test_best:.4f}@{x.best_k} | {x.test_largest:.4f}'
        r.update(EASE=S.loc[ds, 'EASE'], ItemKNN=S.loc[ds, 'ItemKNN'], best15=S.loc[ds, 'best15'], MostPop=S.loc[ds, 'MostPop'])
        rows.append(r)
    print(pd.DataFrame(rows).to_markdown(index=False, floatfmt='.4f'))
    return frozen


def final(variant, method):
    L = load(); P = picks(L); S = stored()
    co = P[(P.variant == variant) & (P.method == method)].set_index('dataset')
    ps = P[(P.variant == 'none') & (P.method == 'puresvd')].set_index('dataset')
    sets = [('20 main', MAIN), ('10 added', ADDED), ('30', MAIN + ADDED)]
    lab = f'{NAMES[method]}, relocation {variant}'
    print(f'# Experiment 9: correction-only as a recommender (frozen variant: {lab})\n')
    print('Design: EXP9_DESIGN.md (7bbf06f), amendments 1 (8b31be7) and 2 (6dbe915): k_max = largest grid value below '
          'min(n, m) for every method; (a), (b) undefined at full rank. Test NDCG@10 unless '
          'stated. Bootstrap 95% CI over datasets, 2,000 resamples, seed 0.\n')
    # 3. hypotheses
    print('## H17-H19 (confirmatory on the 10 added; exploratory on 20 and 30)\n')
    rows = []
    for sl, ds in sets:
        d17 = (co.loc[ds, 'test_largest'] - ps.loc[ds, 'test_best']).to_numpy()
        r18 = (co.loc[ds, 'test_largest'] / co.loc[ds, 'test_best']).to_numpy()
        q19 = (ps.loc[ds, 'test_largest'] / ps.loc[ds, 'test_best']).to_numpy()
        stats = [('H17: CO(largest) - PureSVD(best)', d17, d17, '> 0'), ('H18: CO(largest) / CO(best)', r18, r18 - 0.95, '> 0.95'),
                 ('H19: PureSVD(largest) / PureSVD(best)', q19, 0.5 - q19, '< 0.5')]
        ps_ = [signflip(t) for _, _, t, _ in stats]
        adj = holm(ps_)
        for (name, val, t, crit), p, pa in zip(stats, ps_, adj):
            m, lo, hi = boot(val)
            rows.append({'set': sl, 'hypothesis': name, 'criterion': crit, 'mean [95% CI]': f'{m:+.4f} [{lo:+.4f}, {hi:+.4f}]',
                         'expected sign': f'{int((t > 0).sum())}/{len(t)}', 'p (sign-flip, one-sided)': p,
                         'p Holm (3)': pa, 'supported (Holm < 0.05)': bool(pa < 0.05) if sl == '10 added' else 'exploratory'})
    H = pd.DataFrame(rows)
    print(H.to_markdown(index=False, floatfmt='.4g'))
    H.to_csv('results/exp9/hypotheses.csv', index=False)
    # 1. per dataset
    print('\n## 1. Per dataset: test NDCG@10 at the best k (validation) | at the largest k\n')
    rows = []
    for ds in MAIN + ADDED:
        r = {'dataset': ds, 'group': 'main' if ds in MAIN else 'added'}
        for v, m in [('none', 'puresvd'), (variant, 'uncorrected'), (variant, 'corrected'), (variant, 'correction_only'), (variant, 'holdout_bilinear')]:
            x = P[(P.dataset == ds) & (P.variant == v) & (P.method == m)]
            if len(x):
                x = x.iloc[0]
                r[NAMES[m]] = f'{x.test_best:.4f} (k={x.best_k}) | {x.test_largest:.4f} (k={x.k_max})'
        r.update({c: S.loc[ds, c] for c in ['EASE', 'ItemKNN', 'best15', 'MostPop']})
        rows.append(r)
    T1 = pd.DataFrame(rows)
    print(T1.to_markdown(index=False, floatfmt='.4f'))
    T1.to_csv('results/exp9/per_dataset.csv', index=False)
    # 2. curves
    print('\n## 2. Mean test NDCG@10 against k (grid values below min(n, m); n = datasets with that k)\n')
    Cv = curves(L, sets, ['none', variant])
    print(Cv.to_markdown(index=False))
    Cv.to_csv('results/exp9/curves.csv', index=False)
    print('\n### Full rank (descriptive; datasets with min(n, m) <= 6000), test NDCG@10\n')
    print('Relocation off: U S V\' = M^P is zero on every candidate, so (c) and (d) rank the candidates identically (one row). '
          'Relocation on: M^P = 1 on the relocated cells, which are candidates, so (c) = (d) + 1 there (separate rows).\n')
    print(full_table(L, [variant]).to_markdown(index=False, floatfmt='.4f'))
    print('\nUndefined cells (> 1% of users with all candidate scores tied): ' + undefined_cells(L))
    # 4. ratios
    print('\n## 4. Ratio of CO at the largest k to stored models (descriptive; >= 0.9 "competitive", < 0.75 "not competitive")\n')
    rows = []
    for sl, ds in sets:
        for ref in ['EASE', 'ItemKNN', 'best15']:
            r = co.loc[ds, 'test_largest'] / S.loc[ds, ref]
            rows.append({'set': sl, 'reference': ref, 'median': r.median(), 'min': r.min(), 'max': r.max(),
                         'datasets >= 0.9': f'{int((r >= 0.9).sum())}/{len(r)}'})
    R = pd.DataFrame(rows)
    print(R.to_markdown(index=False, floatfmt='.3f'))
    med = R[(R.set == '30') & (R.reference == 'EASE')]['median'].iloc[0]
    print(f"\nMedian ratio to EASE on the 30: {med:.3f} -> "
          f"{'competitive' if med >= 0.9 else 'not competitive' if med < 0.75 else 'intermediate'} (rule fixed in the design).")
    R.to_csv('results/exp9/ratios.csv', index=False)
    # 5. by-product
    print('\n## 5. By-product: SC_rank with correction-only (pooled recovery of hidden training interactions)\n')
    fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
    rows = {}
    key = {'correction_only': 'correction_only', 'holdout_bilinear': 'holdout_bilinear'}[method]
    for ds in MAIN + ADDED:
        rec = json.load(open(RUNS + f'{ds}__{variant}.json'))['recovery']
        rows[ds] = {f'SC_rank_CO_{t}': np.mean([np.log(d[k][key] / d[k]['pop']) for d in rec]) for t, k in [('k50', '50'), ('kmax', KMAX[ds])]}
    BP = pd.DataFrame(rows).T.join(fu[[A.PRIMARY]])
    BP['SC_rank_stored'] = [exp5.stored_metric(d) for d in BP.index]
    out = []
    for c in ['SC_rank_CO_kmax', 'SC_rank_CO_k50', 'SC_rank_stored']:
        for sl, ds in sets:
            r = A.corr(BP.loc[ds], c, A.PRIMARY)[0]
            out.append({'score': c, 'set': sl, 'Spearman with the gain [95% CI]': f"{r['rho']:+.3f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"})
    print(pd.DataFrame(out).to_markdown(index=False))
    print(f'\nThe stored SC_rank (+0.89 on the 30) uses the corrected reconstruction at k = 50, relocation on, 5 draws; the CO version '
          f'uses 3 draws of the frozen variant (relocation {variant}).')
    BP.to_csv('results/exp9/byproduct.csv')
    # 6. run time
    print('\n## 6. Run time per instance (seconds; this machine, 2 BLAS threads, 3 parallel processes) vs the stored EASE run\n')
    rows = []
    for ds in MAIN + ADDED:
        a = json.load(open(RUNS + f'{ds}__puresvd.json')); b = json.load(open(RUNS + f'{ds}__{variant}.json'))
        rows.append(dict(dataset=ds, puresvd_decomp=a['sec_decomp'], puresvd_eval=a['sec_eval'],
                         variant_decomp_3pert=sum(b['sec_decomp']), variant_total=b['sec_perturb_decomp'] + b['sec_recovery'] + b['sec_eval'],
                         EASE_stored=S.loc[ds, 'EASE_seconds']))
    W = pd.DataFrame(rows)
    print(W.round(0).to_markdown(index=False))
    W.to_csv('results/exp9/runtime.csv', index=False)


if __name__ == '__main__':
    if sys.argv[1] == 'stage1':
        stage1()
    else:
        final(sys.argv[2], sys.argv[3])
