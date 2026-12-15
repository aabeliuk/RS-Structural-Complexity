"""EXPLORATORY Part 2 report (2026-12-15): overall RPA (RecBole EASE; stored Experiment 2 rules + new rules; full = the
main-study EASE run of the seed-0 instance) and long-tail RPA (own EASE evaluation, 12 datasets) for every rule at 50% and
70%, overall and split at the median of the rank-based metric (Phase 1 variant, 20 main datasets); paired differences."""
import glob
import json

import numpy as np
import pandas as pd

import exp1_study_analysis as A

RULES = ['SC_low', 'pop_head', 'CE_low', 'Random', 'Srel', 'comb', 'Srank']
PAIRS = [('Srel', 'pop_head'), ('Srel', 'SC_low'), ('comb', 'pop_head'), ('Srank', 'SC_low')]


def boot(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    m = v[np.random.RandomState(0).randint(0, len(v), size=(2000, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), len(v)


def overall():
    full = {f.split('/')[-1].split('__')[0]: json.load(open(f))['test_ndcg@10'] for f in glob.glob('results/exp1_study/runs/*__b400k_s0__EASE.json')}
    rows = []
    for f in glob.glob('results/exp2/runs/*__B_*_q[57]0__EASE.json'):
        j = json.load(open(f))
        rule = j['condition'][2:].rsplit('_q', 1)[0]
        rule = 'Random' if rule.startswith('Random') else rule
        if rule in RULES:
            rows.append(dict(dataset=j['dataset'], rule=rule, q=int(j['condition'][-2:]), ndcg=j['test_ndcg@10']))
    for f in glob.glob('results/exp6/runs/*.json'):
        j = json.load(open(f))
        assert j['status'] == 'success', f
        rows.append(dict(dataset=j['dataset'], rule=j['rule'], q=int(round(float(j['q']) * 100)), ndcg=j['test_ndcg@10']))
    D = pd.DataFrame(rows).groupby(['dataset', 'rule', 'q']).ndcg.mean().reset_index()
    D['rpa'] = (D.ndcg - D.dataset.map(full)) / D.dataset.map(full)
    return D


def longtail():
    J = pd.DataFrame([json.load(open(f)) for f in glob.glob('results/exp6/longtail/*.json')])
    J['rule'] = J.rule.where(~J.rule.str.startswith('Random'), 'Random')
    f = J[J.rule == 'full'].set_index('dataset')
    J = J[J.rule != 'full'].groupby(['dataset', 'rule', 'q'])[['ndcg_all', 'ndcg_longtail']].mean().reset_index()
    J['q'] = (J.q.astype(float) * 100).round().astype(int)
    J['rpa'] = (J.ndcg_longtail - J.dataset.map(f.ndcg_longtail)) / J.dataset.map(f.ndcg_longtail)
    J['rpa_all_own'] = (J.ndcg_all - J.dataset.map(f.ndcg_all)) / J.dataset.map(f.ndcg_all)
    return J


def tables(D, label, metric, groups):
    out = []
    for q in (50, 70):
        w = D[D.q == q].pivot(index='dataset', columns='rule', values='rpa')
        for gname, ds in groups.items():
            x = w.loc[w.index.intersection(ds)]
            row = dict(table=label, q=q, group=gname, n=len(x))
            for r in RULES:
                if r in x:
                    m, lo, hi, n = boot(x[r])
                    row[r] = f'{m:+.3f} [{lo:+.3f}, {hi:+.3f}]'
            for a, b in PAIRS:
                if a in x and b in x:
                    m, lo, hi, n = boot(x[a] - x[b])
                    row[f'{a}-{b}'] = f'{m:+.4f} [{lo:+.4f}, {hi:+.4f}] ({int(((x[a] - x[b]) > 0).sum())}/{n})'
            out.append(row)
    return pd.DataFrame(out)


def main():
    metric = pd.read_csv('results/exp4/readouts_phase1_values.csv', index_col=0)['R1mic | reloc on | log ratio to popularity']
    med = metric.median()
    groups = {'all': list(metric.index), f'metric > median ({med:.3f})': list(metric[metric > med].index),
              'metric <= median': list(metric[metric <= med].index)}
    D = overall()
    L = longtail()
    print('EXPLORATORY. Part 2: selection rules, EASE, keep 50% and 70%. RPA = (NDCG@10 subset - NDCG@10 full) / NDCG@10 full; '
          'mean over datasets [bootstrap 95% CI]; paired differences with (datasets where positive / n).\n')
    print('A. Overall RPA (RecBole EASE, 20 main datasets)\n')
    print(tables(D, 'overall', metric, groups).T.to_markdown())
    print('\nB. Long-tail RPA (test items outside the top 10% most popular; own EASE evaluation, 12 datasets with <= 25k items)\n')
    print(tables(L, 'long tail', metric, groups).T.to_markdown())
    print('\nCheck: own-evaluation overall RPA vs RecBole overall RPA on the same 12 datasets (max |difference| per rule):')
    chk = L.merge(D, on=['dataset', 'rule', 'q'], suffixes=('_lt', '_rb'))
    print(chk.groupby('rule').apply(lambda x: (x.rpa_all_own - x.rpa_rb).abs().max()).round(5).to_dict())
    D.to_csv('results/exp6/part2_overall.csv', index=False); L.to_csv('results/exp6/part2_longtail.csv', index=False)


if __name__ == '__main__':
    main()
