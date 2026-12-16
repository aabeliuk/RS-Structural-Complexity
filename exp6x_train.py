"""
Experiment 6 extension (EXP6_DESIGN.md, 556e988), Step 2 training on the 10 added datasets.
Conditions (training file only; validation, test, catalog of the seed-0 instance fixed):
  B_<rule>_q<rate>  keep k_u = max(2, round_half_up(q n_u)) per user by the rule (exp2_train.per_user_keep, ties seed 0)
     SC_low / SC_high / SVDho_low / Sim / pop_head / CE_low / Temporal / Random_s0-2   (exp2_train.condition rules)
     pop_tail (keep least popular), Srank (keep highest r_corr), comb (highest r_corr + r_pop), Srel (highest r_corr - r_pop)
  A_noisy, A_SC, A_Random_s0-2   pop_r20 noisy file; remove the 20% highest SC per user (keep >= 2) / at random
Models: EASE (reg_weight of the main study, seed-0 instance; GPU for <= 25,000 items, CPU otherwise), LightGCN at 50%
for SC_low and Random_s0. One process per run, 90-minute limit (failure recorded).
  python exp6x_train.py worker gpu <id> | worker cpu | list
"""
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import exp2_train as T

OUT = 'results/exp6/ext30/'
RUNS, CLAIMS = OUT + 'runs/', OUT + 'claims/'
LIMIT = 5400
ADDED = ['foursquare_TKY', 'mind', 'retailrocket-view', 'ta-feng', 'KGRec-music',               # <= 25k items
         'Amazon_Electronics', 'tmall-buy', 'Amazon_Clothing_Shoes_and_Jewelry', 'gowalla', 'Alibaba-iFashion']
BIG = {'Amazon_Electronics', 'tmall-buy', 'Amazon_Clothing_Shoes_and_Jewelry', 'gowalla', 'Alibaba-iFashion'}
RULES = ['SC_low', 'Random_s0', 'Random_s1', 'Random_s2', 'pop_head', 'SC_high', 'Temporal', 'pop_tail', 'CE_low',
         'SVDho_low', 'Sim', 'Srank', 'comb', 'Srel']
NEW_KEY = {'pop_tail': lambda s: -s['popularity'], 'Srank': lambda s: -s['r_corr'],
           'comb': lambda s: -(s['r_corr'] + s['r_pop']), 'Srel': lambda s: -(s['r_corr'] - s['r_pop'])}


def has_ts(ds):
    return 'timestamp' in pickle.load(open(f'results/exp1_study/splits/{ds}__b400k_s0.pkl', 'rb'))['train']


def jobs():
    ts = {d: has_ts(d) for d in ADDED}
    B = lambda rules, q, model='EASE': [(d, f'B_{r}_q{q}', model) for d in ADDED for r in rules if r != 'Temporal' or ts[d]]
    A = [(d, f'A_{r}', 'EASE') for d in ADDED for r in ['noisy', 'SC', 'Random_s0', 'Random_s1', 'Random_s2']]
    first = B(['SC_low', 'Random_s0', 'Random_s1', 'Random_s2', 'pop_head'], 50) + A
    rest = B([r for r in RULES if r not in ('SC_low', 'Random_s0', 'Random_s1', 'Random_s2', 'pop_head')], 50)
    for q in (70, 90, 30, 10):
        rest += B([r for r in RULES if in_grid(r, q)], q)
    extra = [j for q in (90, 30, 10) for j in B([r for r in RULES if not in_grid(r, q)], q)]   # outside the main grid (amendment 1)
    lgcn = B(['SC_low', 'Random_s0'], 50, 'LightGCN')
    return first + lgcn + rest          # out-of-grid cells (`extra`) dropped, amendment 2


CORE = ('SC_low', 'SC_high', 'Temporal', 'Random_s0', 'Random_s1', 'Random_s2')


def in_grid(rule, q):
    """The selection grid of the 20 main datasets (EXP6_DESIGN amendment 1)."""
    if rule in CORE:
        return True
    if rule in ('SVDho_low', 'Sim', 'pop_head', 'CE_low'):
        return q in (50, 70, 90)
    return q in (50, 70)


def condition(ds, cond):
    sp = pickle.load(open(f'results/exp1_study/splits/{ds}__b400k_s0.pkl', 'rb'))
    raw_index = sp['train'].index
    clean = sp['train'].reset_index(drop=True)
    info = {}
    if cond.startswith('B_'):
        rule, q = cond[2:].rsplit('_q', 1)
        q = int(q) / 100
        n_u = clean.groupby('user_id').size()
        k_u = np.minimum(n_u, np.maximum(2, T.rhu(q * n_u)))
        S = pickle.load(open(OUT + f'scores/{ds}__clean.pkl', 'rb'))
        assert S['n'] == len(clean)
        sc = S['scores']
        if rule in T.KEEP_LOW:
            tr = T.per_user_keep(clean, sc[T.KEEP_LOW[rule]].to_numpy(), k_u)
        elif rule == 'SC_high':
            tr = T.per_user_keep(clean, -sc['SC'].to_numpy(), k_u)
        elif rule == 'Temporal':
            tr = T.per_user_keep(clean, -clean.timestamp.to_numpy(float), k_u)
        elif rule in NEW_KEY:
            tr = T.per_user_keep(clean, NEW_KEY[rule](sc).to_numpy(), k_u)
        else:
            s = int(rule.split('_s')[1])
            tr = T.per_user_keep(clean, np.random.RandomState(1000 + s).rand(len(clean)), k_u, seed=s)
    else:
        rule = cond[2:]
        noisy = pd.read_pickle(OUT + f'injected/{ds}__pop_r20.pkl')
        label = noisy.pop('injected').to_numpy()
        if rule == 'noisy':
            tr = noisy
        else:
            n_u = noisy.groupby('user_id').size()
            k_u = np.minimum(n_u, np.maximum(2, n_u - T.rhu(0.2 * n_u)))
            sc = pickle.load(open(OUT + f'scores/{ds}__pop_r20.pkl', 'rb'))['scores']
            if rule == 'SC':
                tr = T.per_user_keep(noisy, sc['SC'].to_numpy(), k_u)
            else:
                s = int(rule.split('_s')[1])
                tr = T.per_user_keep(noisy, np.random.RandomState(1000 + s).rand(len(noisy)), k_u, seed=s)
            removed = np.setdiff1d(np.arange(len(noisy)), tr.index.to_numpy())
            info.update(removed=int(len(removed)), injected_removed_share=float(label[removed].sum() / max(1, label.sum())),
                        precision_of_removal=float(label[removed].mean()) if len(removed) else float('nan'))
    tr = tr.copy()
    tr.index = raw_index[tr.index.to_numpy()]
    base = sp['train']
    per_user = tr.groupby('user_id').size()
    info.update(n_train=len(tr), n_train_clean=len(base), share_kept=len(tr) / len(base), min_train_per_user=int(per_user.min()),
                users_all_kept=bool(set(per_user.index) == set(base.user_id)))
    return tr, sp, base, info


def run_one(ds, cond, model):
    import ease_gpu  # noqa: F401
    import exp1_rerun as E
    import run_experiments as rx
    tr, sp, base, info = condition(ds, cond)
    rx.CONFIG['epochs'] = E.MAX_EPOCHS
    if model == 'EASE':
        info['ease_reg_weight'] = int(json.load(open(f'results/exp1_study/runs/{ds}__b400k_s0__EASE.json'))['ease_reg_weight'])
        rx.EASE_REG_WEIGHTS = [info['ease_reg_weight']]
    t0 = time.time()
    res = rx.run_single_experiment(tr, sp['test'], model, 'full', 100, len(tr), catalog_df=base, valid_df=sp['valid'])
    res = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in res.items()}
    res.update(dataset=ds, condition=cond, model=model, seconds=time.time() - t0, **info)
    json.dump(res, open(RUNS + f'{ds}__{cond}__{model}.json', 'w'), indent=1, default=str)
    print(f"{ds} {cond} {model}: {res['status']} ndcg@10={res.get('test_ndcg@10')} {res['seconds']:.0f}s", flush=True)


def ready(ds, cond):
    return os.path.exists(OUT + f'scores/{ds}__{"pop_r20" if cond.startswith("A_") else "clean"}.pkl')


def worker(kind, gpu=None):
    os.makedirs(RUNS, exist_ok=True); os.makedirs(CLAIMS, exist_ok=True)
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', RS_TMP_DATASET=f'temp_exp6x_{kind}{gpu if gpu is not None else ""}')
    if kind == 'gpu':
        env.update(RS_EASE_GPU='1', RS_GPU_ID=str(gpu), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    else:
        env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=os.environ.get('CPU_THREADS', '4'), MKL_NUM_THREADS=os.environ.get('CPU_THREADS', '4'))
    mine = lambda j: (j[0] in BIG and j[2] == 'EASE') == (kind == 'cpu')
    while True:
        if os.path.exists(OUT + 'STOP'):
            return
        todo = [j for j in jobs() if mine(j) and not os.path.exists(RUNS + '__'.join(j) + '.json')]
        if not todo:
            return
        job = None
        for j in todo:
            if not ready(j[0], j[1]):
                continue
            try:
                os.mkdir(CLAIMS + '__'.join(j)); job = j; break
            except FileExistsError:
                continue
        if job is None:
            if all(os.path.exists(CLAIMS + '__'.join(j)) for j in todo):
                return
            time.sleep(120); continue
        ds, cond, model = job
        path = RUNS + '__'.join(job) + '.json'
        t0 = time.time()
        with open(OUT + f'train_{kind}{gpu if gpu is not None else ""}.out', 'a') as out:
            p = subprocess.Popen(['nice', '-n', '19', sys.executable, 'exp6x_train.py', 'one', ds, cond, model], env=env,
                                 stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = p.wait(timeout=LIMIT)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 9); p.wait(); rc = 'timeout'
        if not os.path.exists(path):
            json.dump(dict(dataset=ds, condition=cond, model=model, status='failed',
                           error='timeout: more than 90 minutes' if rc == 'timeout' else f'exit code {rc}', seconds=time.time() - t0), open(path, 'w'))
            with open(OUT + 'failures.log', 'a') as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {ds} {cond} {model}: {rc} ({time.time() - t0:.0f}s)\n")
        with open(OUT + 'train.log', 'a') as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {kind}{gpu if gpu is not None else ''} {ds} {cond} {model} rc={rc} {time.time() - t0:.0f}s\n")


if __name__ == '__main__':
    if sys.argv[1] == 'one':
        run_one(*sys.argv[2:5])
    elif sys.argv[1] == 'worker':
        worker(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        J = jobs()
        print(len(J), 'runs;', sum(j[0] in BIG and j[2] == 'EASE' for j in J), 'on CPU')
