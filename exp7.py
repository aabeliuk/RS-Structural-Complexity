"""
Experiment 7 (EXP7_DESIGN.md, 05868de): Experiment 3 rewiring on the 10 added datasets, seed-0 instance.
  rewire  : exp3_rewire.rewire (seed 0) -> results/exp7/rewired/<ds>__q<q>.pkl; invariants asserted (exp3_rewire.check);
            q = 1 asserted identical to results/exp4/phase2/<ds>__null_q1.pkl; then at each q (0 included) the main-study
            predictors (exp3_rewire.predictors) and the rank readout (exp3_readout.run_df, k = 50: plain, corrected,
            popularity R1mic over 5 draws) -> results/exp7/<ds>.json
  worker  : EASE (CPU, RecBole; reg_weight of the main study) on each rewired file q in {0.1, 0.25, 0.5, 0.75, 1};
            'big' = catalogs > 25,000 items, one run at a time; 'small' = the others. 4-hour limit per run.
  one     : a single EASE run (called by the worker in its own process)
  python exp7.py rewire <procs> [ds...] | worker big|small | one <ds> <q>
"""
import json
import os
import pickle
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

OUT = 'results/exp7/'
RUNS = OUT + 'runs/'
LEVELS = [0, 0.1, 0.25, 0.5, 0.75, 1]
SMALL = ['mind', 'foursquare_TKY', 'KGRec-music', 'ta-feng', 'retailrocket-view']
BIG = ['Amazon_Electronics', 'tmall-buy', 'Amazon_Clothing_Shoes_and_Jewelry', 'gowalla', 'Alibaba-iFashion']
ADDED = ['gowalla', 'foursquare_TKY', 'tmall-buy', 'retailrocket-view', 'ta-feng', 'mind', 'Amazon_Electronics',
         'KGRec-music', 'Amazon_Clothing_Shoes_and_Jewelry', 'Alibaba-iFashion']
LIMIT = 4 * 3600


def rewire_job(ds):
    import exp1_study as S
    import exp3_rewire as R3
    import exp3_readout as RO
    path = OUT + f'{ds}.json'
    if os.path.exists(path):
        return
    sp = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))
    t0 = time.time()
    files, stats = R3.rewire(sp)
    t_rw = time.time() - t0
    null = pd.read_pickle(f'results/exp4/phase2/{ds}__null_q1.pkl')
    assert null.equals(files[1]), f'{ds}: q = 1 differs from the Phase 2 null'
    res = dict(dataset=ds, n_train=len(sp['train']), rewire_seconds=t_rw, q1_equals_phase2_null=True, levels={})
    checks = {}
    for q in LEVELS:
        c = R3.check(sp['train'], files[q], sp, sp['items'])
        assert all(c[k] for k in ['users_counts_equal', 'item_counts_equal', 'no_duplicates', 'no_overlap_valid_test',
                                  'same_rows_index', 'item_popularity_ranking_equal']), (ds, q, c)
        checks[q] = c
        files[q].to_pickle(OUT + f'rewired/{ds}__q{q}.pkl')
    print(ds, 'rewired files written', f'{t_rw:.0f}s', {q: round(c['retained_share'], 4) for q, c in checks.items()}, flush=True)
    for q in LEVELS:
        t1 = time.time()
        p = R3.predictors(files[q])
        t2 = time.time()
        ro = RO.run_df(files[q], [50])['50']
        res['levels'][str(q)] = dict(**stats[q], **checks[q], **p, readout_draws=ro, predictor_seconds=t2 - t1,
                                     readout_seconds=time.time() - t2)
        print(ds, q, f"retained {checks[q]['retained_share']:.4f}",
              f"{t2 - t1:.0f}s + {time.time() - t2:.0f}s", flush=True)
    res['seconds'] = time.time() - t0
    json.dump(res, open(path, 'w'), indent=1, default=float)


def run_one(ds, q):
    import exp1_rerun as E
    import run_experiments as rx
    import recbole.trainer.trainer as T
    q = float(q) if q not in ('1', '0') else int(q)
    sp = pickle.load(open(f'results/exp1_study/splits/{ds}__b400k_s0.pkl', 'rb'))
    tr = pd.read_pickle(OUT + f'rewired/{ds}__q{q}.pkl')
    assert tr.index.equals(sp['train'].index)
    rx.CONFIG['epochs'] = E.MAX_EPOCHS
    main = json.load(open(f'results/exp1_study/runs/{ds}__b400k_s0__EASE.json'))
    rx.EASE_REG_WEIGHTS = [int(main['ease_reg_weight'])]
    counter = {'n': 0}
    orig = T.Trainer._valid_epoch

    def counting(self, *a, **k):
        counter['n'] += 1
        return orig(self, *a, **k)
    T.Trainer._valid_epoch = counting
    t0 = time.time()
    res = rx.run_single_experiment(tr, sp['test'], 'EASE', 'full', 100, len(tr), catalog_df=sp['train'], valid_df=sp['valid'])
    res = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in res.items()}
    res.update(dataset=ds, q=q, model='EASE', seconds=time.time() - t0, epochs_run=counter['n'],
               ease_reg_weight=int(main['ease_reg_weight']), threads=os.environ.get('OMP_NUM_THREADS'))
    json.dump(res, open(RUNS + f'{ds}__q{q}__EASE.json', 'w'), indent=1, default=str)
    print(f"{ds} q={q} EASE: {res['status']} ndcg@10={res.get('test_ndcg@10')} {res['seconds']:.0f}s", flush=True)


def worker(kind):
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(OUT + 'failed_runs', exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               RS_TMP_DATASET=f'temp_exp7_{kind}')
    env.pop('RS_EASE_GPU', None)
    jobs = [(d, q) for d in (BIG if kind == 'big' else SMALL) for q in [0.1, 0.25, 0.5, 0.75, 1]]
    tries = {}
    while True:
        if os.path.exists(OUT + 'STOP'):
            return
        pending = [j for j in jobs if not os.path.exists(RUNS + f'{j[0]}__q{j[1]}__EASE.json')]
        if not pending:
            return
        ready = [j for j in pending if os.path.exists(OUT + f'rewired/{j[0]}__q{j[1]}.pkl') and tries.get(j, 0) < 2]
        if not ready:
            if all(tries.get(j, 0) >= 2 for j in pending):
                return
            time.sleep(60)
            continue
        ds, q = ready[0]
        tries[(ds, q)] = tries.get((ds, q), 0) + 1
        path = RUNS + f'{ds}__q{q}__EASE.json'
        t0 = time.time()
        with open(OUT + f'train_{kind}.out', 'a') as out:
            p = subprocess.Popen([sys.executable, 'exp7.py', 'one', ds, str(q)], env=env, stdout=out,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = p.wait(timeout=LIMIT)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 9); p.wait(); rc = 'timeout'
        if not os.path.exists(path):
            json.dump(dict(dataset=ds, q=q, model='EASE', status='failed', seconds=time.time() - t0, attempt=tries[(ds, q)],
                           error='timeout: more than 4 hours' if rc == 'timeout' else f'exit code {rc}'),
                      open(OUT + f'failed_runs/{ds}__q{q}__EASE__try{tries[(ds, q)]}.json', 'w'))
            with open(OUT + 'failures.log', 'a') as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {kind} {ds} q={q}: {rc} ({time.time() - t0:.0f}s), try {tries[(ds, q)]}\n")
        with open(OUT + 'train.log', 'a') as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {kind} {ds} q={q} rc={rc} {time.time() - t0:.0f}s\n")


if __name__ == '__main__':
    os.makedirs(OUT + 'rewired', exist_ok=True)
    if sys.argv[1] == 'rewire':
        with Pool(int(sys.argv[2])) as p:
            p.map(rewire_job, sys.argv[3:] or (SMALL + BIG), chunksize=1)
    elif sys.argv[1] == 'worker':
        worker(sys.argv[2])
    elif sys.argv[1] == 'one':
        run_one(sys.argv[2], sys.argv[3])
