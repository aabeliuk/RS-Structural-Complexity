"""
Experiment 2, Part B analysis (EXP2_DESIGN.md): selection on clean data.
RPA = (NDCG@10 subset - NDCG@10 full) / NDCG@10 full on test; full = the main-study run of the seed-0
instance (same model, reused). Random = mean over its 3 seeds.
  H6 (pre-specified): SC-Low beats Random at 50% -- mean over datasets of RPA(SC_low) - RPA(Random),
  bootstrap 95% CI (2,000 resamples over datasets, seed 0) above 0.
Reported alongside: RPA per rule with CI; SC-Low against SVD-heldout and each other rule (paired);
the Random noise floor (SD of RPA across its 3 seeds, per dataset); datasets where each rule beats Random.
Temporal exists only for datasets with timestamps (paired comparisons use those datasets).
  python exp2_partB_analysis.py [rate] [model]
"""
import glob
import json
import sys

import numpy as np
import pandas as pd

B = 2000
RULES = ['SC_low', 'SC_high', 'SVDho_low', 'Sim', 'pop_head', 'CE_low', 'Temporal', 'Random']


def boot(v):
    v = np.asarray(v, float)
    m = v[np.random.RandomState(0).randint(0, len(v), size=(B, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def load(rate, model):
    runs = pd.DataFrame([json.load(open(f)) for f in glob.glob(f'results/exp2/runs/*__B_*_q{rate}__{model}.json')])
    assert (runs.status == 'success').all(), runs[runs.status != 'success'][['dataset', 'condition', 'error']]
    runs['rule'] = runs.condition.str.replace(r'^B_', '', regex=True).str.replace(r'_q\d+$', '', regex=True)
    full = {f.split('/')[-1].split('__')[0]: json.load(open(f))['test_ndcg@10']
            for f in glob.glob(f'results/exp1_study/runs/*__b400k_s0__{model}.json')}
    runs['full'] = runs.dataset.map(full)
    runs['rpa'] = (runs['test_ndcg@10'] - runs.full) / runs.full
    return runs


def main(rate=50, model='EASE'):
    runs = load(rate, model)
    rnd = runs[runs.rule.str.startswith('Random')]
    floor = rnd.groupby('dataset').rpa.std(ddof=1)
    w = runs[~runs.rule.str.startswith('Random')].pivot(index='dataset', columns='rule', values='rpa')
    w['Random'] = rnd.groupby('dataset').rpa.mean()
    rules = [r for r in RULES if r in w]
    print(f'EXPERIMENT 2, PART B: {model}, keep {rate}% per user; {len(w)} datasets; RPA on test NDCG@10 '
          f'(full = main-study run).\n')
    d = w.SC_low - w.Random
    m, lo, hi = boot(d)
    print(f'H6 (pre-specified): RPA(SC-Low) - RPA(Random) = {m:+.4f} [{lo:+.4f}, {hi:+.4f}]; supported: {lo > 0}; '
          f'SC-Low better than Random on {(d > 0).sum()} of {len(d)} datasets\n')
    rows = []
    for r in rules:
        x = w[r].dropna()
        mm, ll, hh = boot(x)
        row = dict(rule=r, n=len(x), mean_RPA=mm, ci_lo=ll, ci_hi=hh, median_RPA=x.median())
        if r != 'Random':
            dr = (w[r] - w.Random).dropna()
            row.update(beats_random_in=int((dr > 0).sum()), beats_random_beyond_floor=int((dr > 2 * floor[dr.index]).sum()))
        if r != 'SC_low':
            ds = (w.SC_low - w[r]).dropna()
            a, b, c = boot(ds)
            row.update(SC_low_minus_rule=a, diff_ci_lo=b, diff_ci_hi=c, SC_low_better_in=int((ds > 0).sum()))
        rows.append(row)
    t = pd.DataFrame(rows)
    print(t.to_markdown(index=False, floatfmt='.4f'))
    print(f'\nRandom noise floor: SD of RPA across the 3 seeds, per dataset: median {floor.median():.4f}, '
          f'mean {floor.mean():.4f}, max {floor.max():.4f} ({floor.idxmax()}); "beats_random_beyond_floor" counts '
          f'datasets where the rule exceeds Random by more than 2 x that SD.\n')
    print('Per dataset RPA:\n')
    print(w[rules].assign(random_sd=floor).round(4).to_markdown())
    chk = runs.groupby('dataset')[['test_md5', 'valid_md5', 'catalog_md5', 'n_catalog_items', 'n_test_rows', 'n_valid_rows']].nunique().max()
    print(f'\nChecks: distinct test/valid/catalog per dataset over all conditions: {chk.to_dict()}; min training '
          f'interactions per user {runs.min_train_per_user.min()}; every user kept {runs.users_all_kept.all()}; '
          f'share kept {runs.share_kept.min():.3f}-{runs.share_kept.max():.3f}')
    t.to_csv(f'results/exp2/partB_q{rate}_{model}.csv', index=False)
    w.assign(random_sd=floor).to_csv(f'results/exp2/partB_q{rate}_{model}_per_dataset.csv')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50, sys.argv[2] if len(sys.argv) > 2 else 'EASE')
