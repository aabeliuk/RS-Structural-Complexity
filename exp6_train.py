"""
EXPLORATORY Part 2 (2026-12-15): selection rules from the rank-based scores (exp6_rankscore.py, clean condition),
EASE only, keep rates 50% and 70%, same per-user budget as Experiment 2 (max(2, round_half_up(q n_u))).
New rules: Srel (keep the highest S_rel = r_corr - r_pop), comb (keep the highest r_corr + r_pop), Srank (keep the
highest r_corr; included because its kept sets differ from SC_low: 93-95% overlap).
A. Overall RPA of the new rules: RecBole EASE path of Experiment 2 (exp2_train.run_one), results/exp6/runs/.
B. Long-tail RPA for every rule (full, SC_low, pop_head, CE_low, Random_s0-2, Srel, comb, Srank) on the 12 datasets
   with <= 25,000 catalogue items: EASE closed form (exp4_internal.ease_B, reg_weight of the main study), ranking over
   the catalogue with the user's kept training and validation items excluded; NDCG@10 on all test items (overall,
   checked against the stored RecBole values) and on the test items outside the top 10% most popular items (counts in
   the clean training file); users without such test items are left out of the long-tail mean.
  python exp6_train.py workers  |  longtail <procs>  |  report
"""
import glob
import json
import os
import pickle
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.sparse as sp_

import exp2_train as T
import exp1_study_analysis as A

OUT = 'results/exp6/'
RULES6 = ['Srel', 'comb', 'Srank', 'pop_tail']   # pop_tail added 2026-12-15 (mirror of pop_head)
SMALL = ['lastfm', 'RentTheRunway', 'ml-1m', 'steam', 'anime', 'yahoo-music', 'netflix', 'pinterest', 'BeerAdvocate',
         'RateBeer', 'Behance', 'GoodReads']


def key6(rule, R):
    return {'Srel': -(R['corr'] - R['pop']), 'comb': -(R['corr'] + R['pop']), 'Srank': -R['corr']}[rule]


def train_file(ds, rule, q):
    """Kept training rows (original row ids) for a stored Experiment 2 rule or a new rule; q in (0.5, 0.7) or None = full."""
    sp = pickle.load(open(f'results/exp1_study/splits/{ds}__b400k_s0.pkl', 'rb'))
    if rule == 'full':
        return sp['train'], sp
    if rule in RULES6:
        clean = sp['train'].reset_index(drop=True)
        n_u = clean.groupby('user_id').size()
        k_u = np.minimum(n_u, np.maximum(2, T.rhu(q * n_u)))
        if rule == 'pop_tail':     # stored 'popularity' = -count (higher = noise): keep the highest = least popular
            key = -pickle.load(open(f'results/exp2/scores/{ds}__clean.pkl', 'rb'))['scores']['popularity'].to_numpy()
        else:
            key = key6(rule, pickle.load(open(OUT + f'rank/{ds}__clean.pkl', 'rb'))['ranks'])
        tr = T.per_user_keep(clean, key, k_u).copy()
        tr.index = sp['train'].index[tr.index.to_numpy()]
        return tr, sp
    tr, sp, base, info = T.condition(ds, f'B_{rule}_q{int(round(q * 100))}')
    return tr, sp


# ---------------- A: RecBole runs of the new rules
def run_one(ds, rule, q):
    import ease_gpu  # noqa: F401
    import exp1_rerun as E
    import run_experiments as rx
    q = float(q)
    tr, sp = train_file(ds, rule, q)
    rx.CONFIG['epochs'] = E.MAX_EPOCHS
    rx.EASE_REG_WEIGHTS = [int(json.load(open(f'results/exp1_study/runs/{ds}__b400k_s0__EASE.json'))['ease_reg_weight'])]
    t0 = time.time()
    res = rx.run_single_experiment(tr, sp['test'], 'EASE', 'full', 100, len(tr), catalog_df=sp['train'], valid_df=sp['valid'])
    res = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in res.items()}
    res.update(dataset=ds, rule=rule, q=q, seconds=time.time() - t0, n_train=len(tr), min_per_user=int(tr.groupby('user_id').size().min()))
    json.dump(res, open(OUT + f'runs/{ds}__{rule}_q{int(round(q * 100))}.json', 'w'), indent=1, default=str)
    print(ds, rule, q, res['status'], res.get('test_ndcg@10'), f"{res['seconds']:.0f}s", flush=True)


def worker(gpu):
    os.makedirs(OUT + 'runs', exist_ok=True); os.makedirs(OUT + 'claims', exist_ok=True)
    env = dict(os.environ, RS_EASE_GPU='1', RS_GPU_ID=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='4',
               RS_TMP_DATASET=f'temp_exp6_{gpu}')
    jobs = [(d, r, q) for q in (0.5, 0.7) for r in RULES6 for d in T.DATASETS]
    while True:
        todo = [j for j in jobs if not os.path.exists(OUT + f'runs/{j[0]}__{j[1]}_q{int(j[2] * 100)}.json')]
        if not todo:
            return
        ready = [j for j in todo if os.path.exists(OUT + f'rank/{j[0]}__clean.pkl')]
        job = None
        for j in ready:
            try:
                os.mkdir(OUT + f'claims/{j[0]}__{j[1]}_q{int(j[2] * 100)}'); job = j; break
            except FileExistsError:
                continue
        if job is None:
            if len(ready) == 0 or all(os.path.exists(OUT + f'claims/{j[0]}__{j[1]}_q{int(j[2] * 100)}') for j in ready):
                if not [j for j in todo if not os.path.exists(OUT + f'claims/{j[0]}__{j[1]}_q{int(j[2] * 100)}')]:
                    return
                time.sleep(60); continue
        d, r, q = job
        with open(OUT + f'worker{gpu}.out', 'a') as out:
            p = subprocess.run([sys.executable, 'exp6_train.py', 'one', d, r, str(q)], env=env, stdout=out, stderr=subprocess.STDOUT,
                               timeout=5400)
        if not os.path.exists(OUT + f'runs/{d}__{r}_q{int(q * 100)}.json'):
            json.dump(dict(dataset=d, rule=r, q=q, status='failed', error=f'exit {p.returncode}'),
                      open(OUT + f'runs/{d}__{r}_q{int(q * 100)}.json', 'w'))


# ---------------- B: long-tail evaluation with own EASE
DISC = 1.0 / np.log2(np.arange(2, 12))


def ndcg(S, pos_sets):
    out = []
    for j, pos in enumerate(pos_sets):
        top = np.argpartition(-S[j], 9)[:10]
        top = top[np.argsort(-S[j][top], kind='stable')]
        hit = np.array([t in pos for t in top], float)
        out.append((hit * DISC).sum() / DISC[:min(len(pos), 10)].sum())
    return np.array(out)


def evaluate(ds, rule, q):
    import exp4_internal as I
    tr, sp = train_file(ds, rule, q)
    items = list(sp['items'])
    iidx = pd.Series(np.arange(len(items)), index=items)
    users = sorted(sp['test'].user_id.unique())
    uidx = pd.Series(np.arange(len(users)), index=users)
    X = sp_.csr_matrix((np.ones(len(tr), np.float32), (uidx.loc[tr.user_id], iidx.loc[tr.item_id])), shape=(len(users), len(items)))
    hv = pd.concat([tr, sp['valid']])
    H = sp_.csr_matrix((np.ones(len(hv), np.float32), (uidx.loc[hv.user_id], iidx.loc[hv.item_id])), shape=X.shape)
    reg = int(json.load(open(f'results/exp1_study/runs/{ds}__b400k_s0__EASE.json'))['ease_reg_weight'])
    B, dev = I.ease_B(X, reg)
    clean_pop = sp['train'].item_id.value_counts().reindex(items, fill_value=0).to_numpy()
    head = set(np.argsort(-clean_pop, kind='stable')[:int(np.ceil(0.1 * len(items)))])
    pos = sp['test'].groupby('user_id').item_id.agg(lambda s: set(iidx.loc[s]))
    all_n, lt_n = [], []
    for s0 in range(0, len(users), 2000):
        uu = np.arange(s0, min(s0 + 2000, len(users)))
        S = np.where(H[uu].toarray() > 0, -np.inf, X[uu] @ B)
        P = [pos[users[u]] for u in uu]
        all_n += list(ndcg(S, P))
        L = [p - head for p in P]
        keep = [j for j, l in enumerate(L) if l]
        if keep:
            lt_n += list(ndcg(S[keep], [L[j] for j in keep]))
    return dict(dataset=ds, rule=rule, q=q, ndcg_all=float(np.mean(all_n)), ndcg_longtail=float(np.mean(lt_n)),
                users_longtail=len(lt_n), device=dev)


def lt_job(args):
    ds, rule, q = args
    p = OUT + f'longtail/{ds}__{rule}_q{q}.json'
    if os.path.exists(p):
        return
    if rule in RULES6 and not os.path.exists(OUT + f'rank/{ds}__clean.pkl'):
        return
    r = evaluate(ds, rule, q)
    json.dump(r, open(p, 'w'))
    print('LT', ds, rule, q, round(r['ndcg_all'], 4), round(r['ndcg_longtail'], 4), flush=True)


def lt_jobs():
    rules = ['SC_low', 'pop_head', 'CE_low', 'Random_s0', 'Random_s1', 'Random_s2'] + RULES6
    return [(d, 'full', None) for d in SMALL] + [(d, r, q) for d in SMALL for q in (0.5, 0.7) for r in rules]


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'one':
        run_one(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == 'worker':
        worker(int(sys.argv[2]))
    elif cmd == 'longtail':
        os.makedirs(OUT + 'longtail', exist_ok=True)
        while True:
            todo = [j for j in lt_jobs() if not os.path.exists(OUT + f'longtail/{j[0]}__{j[1]}_q{j[2]}.json')]
            if not todo:
                break
            with Pool(int(sys.argv[2])) as p:
                p.map(lt_job, todo, chunksize=1)
            time.sleep(60)
