"""
EXPLORATORY, NOT PRE-SPECIFIED (requested 2026-12-07 after the Step 4 report). Main 20 datasets.

  python exp1_study_exploratory2.py timepop     time-aware most-popular reference (no retraining)
  python exp1_study_exploratory2.py rawpop      Gini / entropy of item popularity on the raw data
  python exp1_study_exploratory2.py report      the three requested analyses

Time-aware most-popular: for each test user, items ranked by the number of training interactions
(all users) with a timestamp strictly earlier than the user's first test interaction; ties in
catalog order; the user's training and validation items skipped (as in the stored reference).
Defined only for datasets with timestamps. Validation: with no time cutoff the code reproduces the
stored most-popular NDCG@10 exactly.
Raw popularity: item counts on the raw file after dropping duplicate user-item pairs (the load step),
before the 5-core filter and sampling; same Gini / normalised entropy formulas as the study.
"""
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import exp1_rerun as E
import exp1_study as S
import exp1_study_analysis as A
import exp1_study_queue as Q

K = 10
DISC = 1.0 / np.log2(np.arange(2, K + 2))


def mp_ndcg(sp, time_aware=True):
    tr, va, te, items = sp['train'], sp['valid'], sp['test'], sp['items']
    n = len(items)
    idx = pd.Series(np.arange(n), index=items)
    tie = (n - np.arange(n)).astype(np.int64)                    # catalog order among equal counts
    t_item = idx.loc[tr.item_id].to_numpy()
    hist = pd.concat([tr, va]).groupby('user_id').item_id.agg(lambda s: idx.loc[s].to_numpy())
    pos = te.groupby('user_id').item_id.agg(lambda s: set(idx.loc[s].to_numpy()))
    if time_aware:
        t_ts = tr.timestamp.to_numpy(float)
        o = np.argsort(t_ts, kind='stable')
        t_item, t_ts = t_item[o], t_ts[o]
        cut = te.groupby('user_id').timestamp.min()
    else:
        t_ts = np.zeros(len(t_item))
        cut = pd.Series(np.inf, index=pos.index)
    cut = cut.sort_values(kind='stable')
    counts = np.zeros(n, np.int64)
    j, out = 0, []
    for u, c in cut.items():
        while j < len(t_item) and t_ts[j] < c:
            counts[t_item[j]] += 1
            j += 1
        key = counts * (n + 1) + tie
        key[hist.get(u, [])] = -1
        top = np.argpartition(-key, K)[:K]
        top = top[np.argsort(-key[top], kind='stable')]
        p = pos[u]
        hit = np.array([t in p for t in top], float)
        out.append((hit * DISC).sum() / DISC[:min(len(p), K)].sum())
    return float(np.mean(out)), float((cut.index.map(lambda u: 0) == 0).mean())


def one(i):
    sp = pickle.load(open(S.SPLITS + f'{i}.pkl', 'rb'))
    has_ts = 'timestamp' in sp['test'] and sp['test'].timestamp.notna().all()
    plain, _ = mp_ndcg(sp, time_aware=False)
    res = dict(instance=i, mp_plain_recomputed=plain, has_ts=has_ts)
    if has_ts:
        tr, te = sp['train'], sp['test']
        res['mp_time_ndcg@10'] = mp_ndcg(sp, True)[0]
        first = te.groupby('user_id').timestamp.min()
        res['share_test_users_no_earlier_train'] = float((first <= tr.timestamp.min()).mean())
    print(i, {k: v for k, v in res.items() if k != 'instance'}, flush=True)
    return res


def timepop():
    insts = [i for g, i in Q.instances() if g == 'main']
    with Pool(8) as p:
        r = pd.DataFrame(p.map(one, insts, chunksize=1))
    r.to_csv(A.OUT + 'exploratory_timepop_instances_main.csv', index=False)


def raw_one(name):
    df, _, _ = S.load(name)
    pop = df.groupby('item_id').size().to_numpy()
    p = pop / pop.sum()
    r = dict(dataset=name, raw_rows=len(df), raw_items=len(pop), gini_raw=E.gini(pop),
             entropy_raw=float(-(p * np.log(p)).sum() / np.log(len(p))))
    print(r, flush=True)
    return r


def rawpop():
    ds = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0).index
    with Pool(4) as p:
        r = pd.DataFrame(p.map(raw_one, list(ds), chunksize=1))
    r.to_csv(A.OUT + 'exploratory_rawpop_main.csv', index=False)


def fmt(r):
    return f"{r['rho']:+.3f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '') + \
           (f" n={r['n']}" if r['n'] != 20 else '')


def report():
    ds = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0)
    it = pd.read_csv(A.OUT + 'instance_table_main.csv')
    print('EXPLORATORY, NOT PRE-SPECIFIED. Main 20 datasets; Spearman, bootstrap 95% CI (2,000, seed 0); '
          '* = CI excludes 0.\n')
    # 1
    V = {'gini_item_pop': 'popularity Gini', 'entropy_item_pop': 'popularity entropy', 'svd_rmse_binary': 'SVD RMSE',
         'sc_rmse_norm_binary': 'RMSE_SC normalised'}
    T = {'log_mp_random_ndcg@10': 'log(most-popular / random)', 'log_best_random_ndcg@10': 'log(best / random)',
         A.PRIMARY: 'log(best / most-popular) [primary]'}
    rows = [{'variable': vl, **{tl: fmt(A.corr(ds, v, t)[0]) for t, tl in T.items()}} for v, vl in V.items()]
    print('1. NDCG@10 targets\n')
    print(pd.DataFrame(rows).to_markdown(index=False))
    # 2
    tp = pd.read_csv(A.OUT + 'exploratory_timepop_instances_main.csv')
    chk = tp.merge(it[['instance', 'mostpop_test_ndcg@10']], on='instance')
    dev = (chk.mp_plain_recomputed - chk['mostpop_test_ndcg@10']).abs().max()
    print(f'\n2. Time-aware most-popular. Validation: code without time cutoff vs stored most-popular NDCG@10, '
          f'max |difference| over 54 instances = {dev:.2e}\n')
    it = it.merge(tp, on='instance')
    it['log_best_mptime'] = np.log(it['best_test_ndcg@10'] / it['mp_time_ndcg@10'])
    it['log_best_mptime_or_plain'] = it.log_best_mptime.fillna(it[A.PRIMARY])
    g = it.groupby('dataset')
    d2 = ds.copy()
    for c in ['mp_time_ndcg@10', 'log_best_mptime', 'log_best_mptime_or_plain', 'share_test_users_no_earlier_train']:
        d2[c] = g[c].mean()
    tab = d2[['mostpop_test_ndcg@10', 'mp_time_ndcg@10', A.PRIMARY, 'log_best_mptime']].dropna()
    tab['ratio_time/plain'] = tab['mp_time_ndcg@10'] / tab['mostpop_test_ndcg@10']
    print(tab.sort_values('log_best_mptime', ascending=False).to_markdown(floatfmt='.4g'))
    print(f"\nDatasets without timestamps (time-aware reference undefined): "
          f"{', '.join(d2.index[d2.log_best_mptime.isna()])}\n")
    ts = d2.dropna(subset=['log_best_mptime'])
    rows = []
    for v, vl in [('sc_rmse_norm_binary', 'H1: RMSE_SC normalised'), ('gini_item_pop', 'popularity Gini')]:
        rows.append({'variable': vl,
                     'primary target, 20 datasets': fmt(A.corr(ds, v, A.PRIMARY)[0]),
                     'primary target, same 14 datasets': fmt(A.corr(ts, v, A.PRIMARY)[0]),
                     'time-aware target, 14 datasets': fmt(A.corr(ts, v, 'log_best_mptime')[0]),
                     'time-aware (standard for the 6 without timestamps), 20': fmt(A.corr(d2, v, 'log_best_mptime_or_plain')[0])})
    print(pd.DataFrame(rows).to_markdown(index=False))
    # 3
    rp = pd.read_csv(A.OUT + 'exploratory_rawpop_main.csv').set_index('dataset')
    d3 = ds.join(rp)
    print('\n3. Gini and entropy on the raw data (deduplicated, before 5-core and sampling)\n')
    rows = []
    for raw, smp, lab in [('gini_raw', 'gini_item_pop', 'popularity Gini'), ('entropy_raw', 'entropy_item_pop', 'popularity entropy')]:
        rows.append({'variable': lab, 'raw vs study sample': fmt(A.corr(d3, raw, smp)[0]),
                     'raw vs primary target': fmt(A.corr(d3, raw, A.PRIMARY)[0]),
                     'study sample vs primary target': fmt(A.corr(d3, smp, A.PRIMARY)[0])})
    print(pd.DataFrame(rows).to_markdown(index=False))
    print()
    print(d3[['raw_rows', 'raw_items', 'gini_raw', 'gini_item_pop', 'entropy_raw', 'entropy_item_pop']].round(4).to_markdown())
    d2.to_csv(A.OUT + 'exploratory_timepop_datasets_main.csv')


if __name__ == '__main__':
    {'timepop': timepop, 'rawpop': rawpop, 'report': report}[sys.argv[1]]()
