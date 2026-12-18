"""
Experiment 6 extension (EXP6_DESIGN.md 556e988, amendment 1 f197f66): reports.
  early   H3', H14 (scores), H5', H6' (EASE runs) on the 10 added; same statistics as exp2_partA_analysis,
          exp2_partA_utility, exp2_partB_analysis (bootstrap 2,000 resamples over datasets, seed 0); H14 exact
          sign-flip test; the 20 main from stored values (exploratory for H14), pooled 30 labelled.
  python exp6x_report.py early
"""
import glob
import itertools
import json
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MAIN = ['Amazon_Books', 'Amazon_Grocery_and_Gourmet_Food', 'Amazon_Movies_and_TV', 'BeerAdvocate', 'Behance',
        'DianPing', 'Food', 'GoodReads', 'RateBeer', 'RentTheRunway', 'Twitch-100k', 'anime', 'book-crossing',
        'lastfm', 'ml-1m', 'netflix', 'pinterest', 'steam', 'yahoo-music', 'yelp2022']
ADDED = ['gowalla', 'foursquare_TKY', 'tmall-buy', 'retailrocket-view', 'ta-feng', 'mind', 'Amazon_Electronics',
         'KGRec-music', 'Amazon_Clothing_Shoes_and_Jewelry', 'Alibaba-iFashion']
OUT = 'results/exp6/ext30/'
CONDS = ['pop_r20', 'pop_r10', 'pop_r30', 'uni_r20']
SC_NAMES = {'S_rank_corr': 'S_rank (corrected)', 'S_rank_plain': 'S_rank (plain)', 'S_rel': 'S_rel (corrected)'}
SCORES = ['SC', 'S_rank (corrected)', 'S_rank (plain)', 'SVD_heldout', 'SVD_insample', 'CE_loss', 'Sim', 'BPR_loss',
          'popularity', 'S_rel (corrected)']


def boot(v):
    v = np.asarray(v, float)
    m = v[np.random.RandomState(0).randint(0, len(v), size=(2000, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def signflip(d):
    """One-sided exact sign-flip test of mean(d) > 0 (all 2^n sign patterns)."""
    d = np.asarray(d, float)
    S = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float(((S * np.abs(d)).mean(axis=1) >= d.mean() - 1e-15).mean())


def fmt(v):
    m, lo, hi = boot(v)
    return f'{m:+.4f} [{lo:+.4f}, {hi:+.4f}] ({int((np.asarray(v) > 0).sum())}/{len(v)})'


def auc_added():
    rows = []
    for ds in ADDED:
        for c in CONDS:
            S = pickle.load(open(OUT + f'scores/{ds}__{c}.pkl', 'rb'))
            y = S['label'].values
            for s in ['SC', 'SVD_heldout', 'SVD_insample', 'CE_loss', 'Sim', 'BPR_loss', 'popularity', 'S_rank_corr', 'S_rank_plain', 'S_rel']:
                rows.append(dict(dataset=ds, condition=c, score=SC_NAMES.get(s, s), auc=roc_auc_score(y, S['scores'][s].values)))
    A = pd.DataFrame(rows)
    A.to_csv(OUT + 'auc_added.csv', index=False)
    return A


def auc_main():
    a = pd.read_csv('results/exp2/partA_auc.csv')[['dataset', 'condition', 'score', 'auc']]
    b = pd.read_csv('results/exp6/rank_auc.csv')
    b = b[b.score.isin(['S_rank (corrected)', 'S_rank (plain)', 'S_rel (corrected)'])]
    return pd.concat([a, b])


def early():
    print('EXPERIMENT 6 EXTENSION, early results (EXP6_DESIGN.md 556e988, amendment 1 f197f66).\n'
          'Mean [bootstrap 95% CI over datasets] (datasets positive / n). 20 main = stored values; 30 = pooled.\n')
    Aa, Am = auc_added(), auc_main()
    A = pd.concat([Am.assign(group='main'), Aa.assign(group='added')])
    # ---- H3'
    sc20 = Aa[(Aa.condition == 'pop_r20') & (Aa.score == 'SC')].set_index('dataset').auc.loc[ADDED]
    m, lo, hi = boot(sc20)
    print(f"H3' (replication, 10 added): mean AUC(SC) at pop_r20 = {m:.4f} [{lo:.4f}, {hi:.4f}]; CI above 0.5: {lo > 0.5}; "
          f"AUC > 0.5 on {(sc20 > 0.5).sum()}/10\n")
    # ---- H14
    w = A[A.condition.isin(CONDS)].pivot_table(index=['dataset', 'condition'], columns='score', values='auc')
    d = (w['S_rank (corrected)'] - w['SC']).groupby('dataset').mean()
    rows = []
    for lab, ds in [('10 added (confirmatory)', ADDED), ('20 main (exploratory)', MAIN), ('30 pooled', MAIN + ADDED)]:
        x = d.loc[ds]
        rows.append(dict(set=lab, n=len(x), mean_diff=fmt(x), p_signflip=signflip(x) if len(x) <= 20 else np.nan))
    print('H14: AUC(S_rank corrected) - AUC(SC), per dataset mean over pop_r10/r20/r30 and uni_r20; one-sided exact sign-flip test')
    print(pd.DataFrame(rows).to_markdown(index=False, floatfmt='.6f'))
    p14 = rows[0]['p_signflip']
    print(f'H14 Holm with H15 (pending): adjusted p <= 2 x p = {2 * p14:.6f} whatever H15 gives; '
          f'{"supported regardless of H15" if 2 * p14 < 0.05 and d.loc[ADDED].mean() > 0 else "decided when H15 is available"}\n')
    print('Per dataset (added), S_rank corrected - SC by setting:\n' +
          (w['S_rank (corrected)'] - w['SC']).unstack('condition').loc[ADDED, CONDS].round(4).to_markdown())
    # ---- noise AUC table, 20 / 10 / 30
    rows = []
    for c in CONDS:
        for s in SCORES:
            x = A[(A.condition == c) & (A.score == s)].set_index('dataset').auc
            row = dict(condition=c, score=s)
            for lab, ds in [('main_20', MAIN), ('added_10', ADDED), ('pooled_30', MAIN + ADDED)]:
                xx = x.reindex(ds).dropna()
                if len(xx):
                    m, lo, hi = boot(xx)
                    row[lab] = f'{m:.4f} [{lo:.4f}, {hi:.4f}]' + ('' if len(xx) == len(ds) else f' n={len(xx)}')
            rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(OUT + 'table_noise_auc.csv', index=False)
    print('\nNoise detection AUC (higher score = noise), mean [bootstrap 95% CI]\n' + T.to_markdown(index=False))
    print('\nPer dataset AUC, added, pop_r20:\n' + Aa[Aa.condition == 'pop_r20'].pivot(index='dataset', columns='score', values='auc')
          .loc[ADDED, [s for s in SCORES]].round(4).to_markdown())
    # ---- H5', H6'
    R = pd.DataFrame([json.load(open(f)) for f in glob.glob(OUT + 'runs/*__EASE.json')])
    full = {d: json.load(open(f'results/exp1_study/runs/{d}__b400k_s0__EASE.json'))['test_ndcg@10'] for d in ADDED}
    a = R[R.condition.isin(['A_SC', 'A_Random_s0', 'A_Random_s1', 'A_Random_s2', 'A_noisy'])]
    need5 = {(d, c) for d in ADDED for c in ['A_SC', 'A_Random_s0', 'A_Random_s1', 'A_Random_s2']}
    have5 = {(r.dataset, r.condition) for r in a.itertuples() if r.status == 'success'}
    if need5 <= have5:
        rnd = a[a.condition.str.startswith('A_Random')].groupby('dataset')['test_ndcg@10'].mean()
        sc = a[a.condition == 'A_SC'].set_index('dataset')['test_ndcg@10']
        diff = (sc - rnd).loc[ADDED]
        m, lo, hi = boot(diff)
        print(f"\nH5' (replication, EASE): NDCG@10(SC removal) - NDCG@10(random removal) = {m:+.5f} [{lo:+.5f}, {hi:+.5f}]; "
              f"CI above 0: {lo > 0}; SC better on {(diff > 0).sum()} of 10")
        noisy = a[a.condition == 'A_noisy'].set_index('dataset')['test_ndcg@10']
        print('Per dataset (NDCG@10): \n' + pd.DataFrame({'clean': pd.Series(full), 'noisy': noisy, 'SC_removal': sc, 'random_removal_mean3': rnd,
                                                          'SC_minus_random': diff}).loc[ADDED].round(5).to_markdown())
        share = a[a.condition.isin(['A_SC', 'A_Random_s0'])].pivot(index='dataset', columns='condition', values='injected_removed_share')
        print('Share of injected removed: SC mean %.3f, Random_s0 mean %.3f' % (share.A_SC.mean(), share.A_Random_s0.mean()))
    else:
        print(f"\nH5': waiting, {len(need5 - have5)} runs missing: {sorted(need5 - have5)}")
    b = R[R.condition.isin(['B_SC_low_q50', 'B_Random_s0_q50', 'B_Random_s1_q50', 'B_Random_s2_q50'])]
    need6 = {(d, c) for d in ADDED for c in ['B_SC_low_q50', 'B_Random_s0_q50', 'B_Random_s1_q50', 'B_Random_s2_q50']}
    have6 = {(r.dataset, r.condition) for r in b.itertuples() if r.status == 'success'}
    if need6 <= have6:
        b = b.assign(rpa=(b['test_ndcg@10'] - b.dataset.map(full)) / b.dataset.map(full))
        rnd = b[b.condition.str.startswith('B_Random')].groupby('dataset').rpa.mean()
        floor = b[b.condition.str.startswith('B_Random')].groupby('dataset').rpa.std(ddof=1)
        scl = b[b.condition == 'B_SC_low_q50'].set_index('dataset').rpa
        diff = (scl - rnd).loc[ADDED]
        m, lo, hi = boot(diff)
        print(f"\nH6' (replication, EASE, 50% kept): RPA(SC_low) - RPA(Random) = {m:+.4f} [{lo:+.4f}, {hi:+.4f}]; CI above 0: {lo > 0}; "
              f"SC_low better on {(diff > 0).sum()} of 10")
        print(pd.DataFrame({'RPA_SC_low': scl, 'RPA_Random_mean3': rnd, 'Random_SD3': floor, 'diff': diff}).loc[ADDED].round(4).to_markdown())
    else:
        print(f"\nH6': waiting, {len(need6 - have6)} runs missing: {sorted(need6 - have6)}")


def h56_diffs():
    """Per-dataset H5 and H6 differences on the 30 datasets (20 main from the stored Experiment 2 runs)."""
    out = {}
    for lab, root, dss in [('main', 'results/exp2/runs/', MAIN), ('added', OUT + 'runs/', ADDED)]:
        R = pd.DataFrame([json.load(open(f)) for f in glob.glob(root + '*__EASE.json')])
        R = R[R.dataset.isin(dss)]
        assert (R.status == 'success').all()
        full = {d: json.load(open(f'results/exp1_study/runs/{d}__b400k_s0__EASE.json'))['test_ndcg@10'] for d in dss}
        a = R[R.condition.str.startswith('A_')]
        h5 = a[a.condition == 'A_SC'].set_index('dataset')['test_ndcg@10'] - \
            a[a.condition.str.startswith('A_Random')].groupby('dataset')['test_ndcg@10'].mean()
        b = R[R.condition.isin(['B_SC_low_q50', 'B_Random_s0_q50', 'B_Random_s1_q50', 'B_Random_s2_q50'])]
        b = b.assign(rpa=(b['test_ndcg@10'] - b.dataset.map(full)) / b.dataset.map(full))
        h6 = b[b.condition == 'B_SC_low_q50'].set_index('dataset').rpa - b[b.condition.str.startswith('B_Random')].groupby('dataset').rpa.mean()
        assert len(h5.dropna()) == len(dss) and len(h6.dropna()) == len(dss)
        out[lab] = pd.DataFrame({'H5': h5, 'H6': h6}).loc[dss]
    return out


def h56_table():
    D = h56_diffs()
    rows = []
    for h, what in [('H5', 'NDCG@10(SC removal) - NDCG@10(random removal), EASE, pop_r20'),
                    ('H6', 'RPA(SC_low) - RPA(Random), EASE, 50% kept')]:
        for lab, x in [('20 main', D['main'][h]), ('10 added', D['added'][h]), ('30 pooled', pd.concat([D['main'][h], D['added'][h]]))]:
            m, lo, hi = boot(x)
            loo = np.array([x.drop(d).mean() for d in x.index])
            rows.append({'test': h, 'set': lab, 'n': len(x), 'mean [bootstrap 95% CI]': f'{m:+.5f} [{lo:+.5f}, {hi:+.5f}]',
                         'positive': f'{int((x > 0).sum())}/{len(x)}', 'leave-one-dataset-out mean range':
                         f'[{loo.min():+.5f} (without {x.index[loo.argmin()]}), {loo.max():+.5f} (without {x.index[loo.argmax()]})]'})
    T = pd.DataFrame(rows)
    T.to_csv(OUT + 'table_h5_h6.csv', index=False)
    print('H5 / H6 on 20, 10 and 30 (30 = pooled; bootstrap 2,000 resamples over datasets, seed 0)\n' + T.to_markdown(index=False))
    print('\nNote: RecBole stores NDCG@10 rounded to 4 decimals and no per-user values are stored, so the run values '
          '(e.g. ta-feng, three Random seeds all 0.0397 at 50%) are used as stored.')
    return T


def lt(ds, rule):
    q = 'None' if rule == 'full' else '0.5'
    for root in (OUT + 'longtail/', 'results/exp6/longtail/'):
        p = root + f'{ds}__{rule}_q{q}.json'
        try:
            return json.load(open(p))['ndcg_longtail']
        except FileNotFoundError:
            continue
    return np.nan


def h15(p14=0.0009765625):
    rows = [dict(dataset=d, full=lt(d, 'full'), SC_low=lt(d, 'SC_low'), pop_head=lt(d, 'pop_head')) for d in ADDED]
    D = pd.DataFrame(rows).set_index('dataset')
    D['rule_ii'] = D.full > 0
    D['rpa_SC_low'] = (D.SC_low - D.full) / D.full
    D['rpa_pop_head'] = (D.pop_head - D.full) / D.full
    D['rpa_diff'] = D.rpa_SC_low - D.rpa_pop_head
    D['abs_diff'] = D.SC_low - D.pop_head
    E = D[D.rule_ii]
    p15 = signflip(E.rpa_diff)
    ps = np.array([p14, p15])
    o = np.argsort(ps); adj = np.empty(2); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (2 - r) * ps[i])); adj[i] = run
    p_sec = signflip(D.abs_diff)
    print('H15 (EXP6_DESIGN amendment 1): long tail = test items outside the top 10% most popular (clean training counts); '
          'own EASE evaluation, 50% kept.\n')
    print(f'Rule (ii), full-data long-tail NDCG@10 > 0: {int(D.rule_ii.sum())}/10 added pass; fail: {list(D.index[~D.rule_ii]) or "none"}\n')
    print(f'H15 primary, {len(E)} added datasets: long-tail RPA(SC_low) - RPA(pop_head) = {fmt(E.rpa_diff)}; exact sign-flip p = {p15:.6f}; '
          f'Holm with H14 (p = {p14:.6f}): adjusted p H14 = {adj[0]:.6f}, H15 = {adj[1]:.6f}; '
          f'H15 supported: {adj[1] < 0.05 and E.rpa_diff.mean() > 0}; H14 supported: {adj[0] < 0.05}')
    print(f'H15 secondary (not in the Holm family), 10 added: absolute long-tail NDCG@10 SC_low - pop_head = {fmt(D.abs_diff)}; '
          f'exact sign-flip p = {p_sec:.6f}\n')
    print(D.round(5).to_markdown())
    D.to_csv(OUT + 'h15_added.csv')


if __name__ == '__main__':
    {'early': early, 'h56': h56_table, 'h15': h15}[sys.argv[1]]()
