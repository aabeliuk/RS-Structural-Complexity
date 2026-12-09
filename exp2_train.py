"""
Experiment 2 training (EXP2_DESIGN.md; order and the 10%/30% addition: EXP2_DEVIATIONS.md 2026-12-08).

Every condition changes the training file only. Validation, test and the item catalog are those of the
seed-0 instance of the main study (catalog = items of the clean training file plus test-only items,
passed as catalog_df), identical for every condition. Each user keeps at least 2 training interactions.

Part B (clean training data), keep rate q: per user keep k_u = max(2, round_half_up(q * n_u)) (at most
n_u) interactions, chosen by the rule; ties broken at random (seed 0).
  SC_low / SC_high       lowest / highest SC (Part A scorer on the clean matrix)
  SVDho_low              lowest SVD-heldout
  Sim                    most similar to the user's other items
  pop_head               most popular items
  CE_low                 lowest cross-entropy loss
  Temporal               most recent (datasets with timestamps only)
  Random_s0..s2          uniformly at random, seeds 0, 1, 2
Part A utility (noisy training data, r = 0.2 popularity noise): per user remove m_u = round_half_up(0.2 n_u)
highest-scored interactions, keeping at least 2: SC, SVDho, Sim, CE, Random_s0..s2; plus A_noisy (no
removal). The clean condition is the main-study run (reused).
Models: EASE with reg_weight fixed to the main-study choice on the seed-0 instance (CPU); LightGCN with
the main-study settings (GPU). One process per run, 90-minute limit (logged as a failure).

  python exp2_train.py worker gpu <id>  |  python exp2_train.py worker cpu  |  python exp2_train.py list
"""
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np
import pandas as pd

OUT = 'results/exp2/'
RUNS, CLAIMS = OUT + 'runs/', OUT + 'claims/'
LIMIT = 5400
DATASETS = ['Amazon_Books', 'Amazon_Grocery_and_Gourmet_Food', 'Amazon_Movies_and_TV', 'BeerAdvocate', 'Behance',
            'DianPing', 'Food', 'GoodReads', 'RateBeer', 'RentTheRunway', 'Twitch-100k', 'anime', 'book-crossing',
            'lastfm', 'ml-1m', 'netflix', 'pinterest', 'steam', 'yahoo-music', 'yelp2022']
B_RULES = ['SC_low', 'SC_high', 'SVDho_low', 'Sim', 'pop_head', 'CE_low', 'Temporal', 'Random_s0', 'Random_s1', 'Random_s2']
CORE4 = ['SC_low', 'SC_high', 'Temporal', 'Random_s0', 'Random_s1', 'Random_s2']
A_RULES = ['SC', 'SVDho', 'Sim', 'CE', 'Random_s0', 'Random_s1', 'Random_s2']
# stored scores are oriented higher = noise; "low" rules keep the lowest stored score
KEEP_LOW = {'SC_low': 'SC', 'SVDho_low': 'SVD_heldout', 'Sim': 'Sim', 'pop_head': 'popularity', 'CE_low': 'CE_loss'}
REMOVE_HIGH = {'SC': 'SC', 'SVDho': 'SVD_heldout', 'Sim': 'Sim', 'CE': 'CE_loss'}


def has_ts(ds):
    return 'timestamp' in pickle.load(open(f'results/exp1_study/splits/{ds}__b400k_s0.pkl', 'rb'))['train']


def queues():
    """(gpu jobs, cpu jobs) as lists of (dataset, condition, model), in execution order."""
    dss = DATASETS
    ts = {d: has_ts(d) for d in dss}
    b = lambda rules, q, model: [(d, f'B_{r}_q{q}', model) for d in dss for r in rules if r != 'Temporal' or ts[d]]
    a = lambda rules, model: [(d, f'A_{r}', model) for d in dss for r in rules]
    gpu = b(['SC_low', 'SVDho_low', 'Sim', 'Random_s0'], 50, 'LightGCN') + a(['noisy', 'SC', 'SVDho', 'Random_s0'], 'LightGCN')
    # order (EXP2_DEVIATIONS 2026-12-09): 50%, Part A utility, 70%; the 90%, 10% and 30% rates are paused
    # until the study owner releases them (file results/exp2/RELEASE_RATES)
    cpu = b(B_RULES, 50, 'EASE') + a(['noisy'] + A_RULES, 'EASE') + b(B_RULES, 70, 'EASE')
    if os.path.exists(OUT + 'RELEASE_RATES'):
        cpu += b(B_RULES, 90, 'EASE') + b(CORE4, 10, 'EASE') + b(CORE4, 30, 'EASE')
    return gpu, cpu


def rhu(x):
    return np.floor(x + 0.5).astype(int)


def per_user_keep(df, key, k_u, seed=0):
    """Keep, per user, the first k_u rows in ascending `key` (ties at random, seeded)."""
    d = df.assign(_k=key, _t=np.random.RandomState(seed).rand(len(df)))
    d = d.sort_values(['user_id', '_k', '_t'], kind='stable')
    rank = d.groupby('user_id', sort=False).cumcount()
    keep = rank.to_numpy() < d.user_id.map(k_u).to_numpy()
    return df.loc[d.index[keep]]


def condition(ds, cond):
    """Training file of a condition, the split files, and condition-level facts."""
    sp = pickle.load(open(f'results/exp1_study/splits/{ds}__b400k_s0.pkl', 'rb'))
    raw_index = sp['train'].index            # original row ids (the leak guard compares them with valid/test)
    clean = sp['train'].reset_index(drop=True)   # positions 0..n-1, aligned with the stored scores
    info = {}
    if cond.startswith('B_'):
        rule, q = cond[2:].rsplit('_q', 1)
        q = int(q) / 100
        n_u = clean.groupby('user_id').size()
        k_u = np.minimum(n_u, np.maximum(2, rhu(q * n_u)))
        sc = pickle.load(open(OUT + f'scores/{ds}__clean.pkl', 'rb'))['scores']
        if rule in KEEP_LOW:
            tr = per_user_keep(clean, sc[KEEP_LOW[rule]].to_numpy(), k_u)
        elif rule == 'SC_high':
            tr = per_user_keep(clean, -sc['SC'].to_numpy(), k_u)
        elif rule == 'Temporal':
            tr = per_user_keep(clean, -clean.timestamp.to_numpy(float), k_u)
        else:
            s = int(rule.split('_s')[1])
            tr = per_user_keep(clean, np.random.RandomState(1000 + s).rand(len(clean)), k_u, seed=s)
        base = clean
    else:
        rule = cond[2:]
        noisy = pd.read_pickle(OUT + f'injected/{ds}__pop_r20.pkl')
        label = noisy.pop('injected').to_numpy()                 # labels never reach training
        if rule == 'noisy':
            tr = noisy
        else:
            n_u = noisy.groupby('user_id').size()
            k_u = np.minimum(n_u, np.maximum(2, n_u - rhu(0.2 * n_u)))
            sc = pickle.load(open(OUT + f'scores/{ds}__pop_r20.pkl', 'rb'))['scores']
            if rule in REMOVE_HIGH:
                tr = per_user_keep(noisy, sc[REMOVE_HIGH[rule]].to_numpy(), k_u)   # keep the lowest = remove the highest
            else:
                s = int(rule.split('_s')[1])
                tr = per_user_keep(noisy, np.random.RandomState(1000 + s).rand(len(noisy)), k_u, seed=s)
            removed = np.setdiff1d(np.arange(len(noisy)), tr.index.to_numpy())
            info['removed'] = int(len(removed))
            info['injected_removed_share'] = float(label[removed].sum() / max(1, label.sum()))
            info['precision_of_removal'] = float(label[removed].mean()) if len(removed) else float('nan')
        base = clean
    tr = tr.copy()
    tr.index = raw_index[tr.index.to_numpy()]   # back to the original row ids
    base = sp['train']
    per_user = tr.groupby('user_id').size()
    h = lambda df: hashlib.md5(pd.util.hash_pandas_object(df[['user_id', 'item_id']], index=False).values).hexdigest()
    info.update(n_train=len(tr), n_train_clean=len(base), share_kept=len(tr) / len(base),
                min_train_per_user=int(per_user.min()), users_all_kept=bool(set(per_user.index) == set(base.user_id)),
                valid_md5=h(sp['valid']), test_md5=h(sp['test']), catalog_md5=hashlib.md5(
                    '\n'.join(sorted(map(str, base.item_id.unique()))).encode()).hexdigest())
    return tr, sp, base, info


def run_one(ds, cond, model):
    import ease_gpu  # noqa: F401  EASE on GPU for catalogs <= 25,000 items when RS_EASE_GPU=1
    import exp1_rerun as E
    import run_experiments as rx
    import recbole.trainer.trainer as T
    path = RUNS + f'{ds}__{cond}__{model}.json'
    tr, sp, base, info = condition(ds, cond)
    rx.CONFIG['epochs'] = E.MAX_EPOCHS
    if model == 'EASE':
        main = json.load(open(f'results/exp1_study/runs/{ds}__b400k_s0__EASE.json'))
        rx.EASE_REG_WEIGHTS = [int(main['ease_reg_weight'])]
        info['ease_reg_weight'] = int(main['ease_reg_weight'])
    counter = {'n': 0}
    orig = T.Trainer._valid_epoch

    def counting(self, *a, **k):
        counter['n'] += 1
        return orig(self, *a, **k)
    T.Trainer._valid_epoch = counting
    t0 = time.time()
    res = rx.run_single_experiment(tr, sp['test'], model, 'full', 100, len(tr), catalog_df=base, valid_df=sp['valid'])
    res = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in res.items()}
    res.update(dataset=ds, condition=cond, model=model, seconds=time.time() - t0, epochs_run=counter['n'], **info)
    json.dump(res, open(path, 'w'), indent=1, default=str)
    print(f"{ds} {cond} {model}: {res['status']} ndcg@10={res.get('test_ndcg@10')} {res['seconds']:.0f}s", flush=True)


def worker(kind, gpu=None):
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(CLAIMS, exist_ok=True)
    gq, cq = queues()
    jobs = gq if kind == 'gpu' else cq
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='4' if kind == 'gpu' else '8',
               MKL_NUM_THREADS='4' if kind == 'gpu' else '8', RS_TMP_DATASET=f'temp_exp2_{kind}{gpu or ""}')
    if kind == 'gpu':
        env['RS_GPU_ID'] = str(gpu)
    else:
        env['CUDA_VISIBLE_DEVICES'] = ''
    for ds, cond, model in jobs:
        if os.path.exists(OUT + 'STOP'):
            return
        path = RUNS + f'{ds}__{cond}__{model}.json'
        if os.path.exists(path):
            continue
        try:
            os.mkdir(CLAIMS + f'{ds}__{cond}__{model}')
        except FileExistsError:
            continue
        t0 = time.time()
        with open(OUT + f'train_{kind}{gpu or ""}.out', 'a') as out:
            p = subprocess.Popen([sys.executable, 'exp2_train.py', 'one', ds, cond, model], env=env, stdout=out,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = p.wait(timeout=LIMIT)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 9)
                p.wait()
                rc = 'timeout'
        if not os.path.exists(path):
            json.dump(dict(dataset=ds, condition=cond, model=model, status='failed',
                           error='timeout: more than 90 minutes' if rc == 'timeout' else f'exit code {rc}',
                           seconds=time.time() - t0), open(path, 'w'))
            with open(OUT + 'failures.log', 'a') as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {ds} {cond} {model}: {rc} ({time.time() - t0:.0f}s)\n")
        with open(OUT + 'train.log', 'a') as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {kind}{gpu or ''} {ds} {cond} {model} rc={rc} "
                    f"{time.time() - t0:.0f}s\n")


if __name__ == '__main__':
    if sys.argv[1] == 'one':
        run_one(*sys.argv[2:5])
    elif sys.argv[1] == 'worker':
        worker(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        g, c = queues()
        print(len(g), 'GPU runs;', len(c), 'CPU runs')
