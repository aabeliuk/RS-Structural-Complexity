"""
Experiment 3 fits (EXP3_DESIGN.md), and the GPU worker shared with the remaining Experiment 2 EASE runs.

Fits: EASE (reg_weight fixed to the main-study choice of the seed-0 instance) at q in {0.1, 0.25, 0.5,
0.75, 1}; LightGCN (main-study settings) at q in {0.5, 1}; q = 0 reuses the main-study runs. Training
file = the rewired file; validation, test and the item catalog (catalog_df = the original training
file) are those of the seed-0 instance. One process per run, 90-minute limit.

GPU worker: takes the next Experiment 3 fit whose rewired file exists; otherwise the next Experiment 2
EASE run (shared queue and claims with the CPU worker, order of exp2_train.queues()).
  python exp3_train.py worker <gpu>   |   python exp3_train.py one <dataset> <q> <model>
"""
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

import exp2_train as X2

OUT = 'results/exp3/'
RUNS, CLAIMS = OUT + 'runs/', OUT + 'claims/'
DATASETS = X2.DATASETS
JOBS = [(d, q, 'EASE') for d in DATASETS for q in [0.1, 0.25, 0.5, 0.75, 1]] + \
       [(d, q, 'LightGCN') for d in DATASETS for q in [0.5, 1]]


def run_one(ds, q, model):
    import ease_gpu  # noqa: F401  EASE on GPU for catalogs <= 25,000 items when RS_EASE_GPU=1
    import exp1_rerun as E
    import run_experiments as rx
    import recbole.trainer.trainer as T
    import pandas as pd
    q = float(q) if q not in ('1', '0') else int(q)
    sp = pickle.load(open(f'results/exp1_study/splits/{ds}__b400k_s0.pkl', 'rb'))
    tr = pd.read_pickle(OUT + f'rewired/{ds}__q{q}.pkl')
    assert tr.index.equals(sp['train'].index)
    rx.CONFIG['epochs'] = E.MAX_EPOCHS
    info = {}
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
    res = rx.run_single_experiment(tr, sp['test'], model, 'full', 100, len(tr), catalog_df=sp['train'], valid_df=sp['valid'])
    res = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in res.items()}
    res.update(dataset=ds, q=q, model=model, seconds=time.time() - t0, epochs_run=counter['n'], **info)
    json.dump(res, open(RUNS + f'{ds}__q{q}__{model}.json', 'w'), indent=1, default=str)
    print(f"{ds} q={q} {model}: {res['status']} ndcg@10={res.get('test_ndcg@10')} {res['seconds']:.0f}s", flush=True)


def claim(dirpath, name):
    try:
        os.mkdir(dirpath + name)
        return True
    except FileExistsError:
        return False


def execute(cmd, path, env, label, log_dir, fail_meta):
    t0 = time.time()
    with open(log_dir + 'gpu_worker.out', 'a') as out:
        p = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = p.wait(timeout=X2.LIMIT)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)
            p.wait()
            rc = 'timeout'
    if not os.path.exists(path):
        json.dump(dict(**fail_meta, status='failed', seconds=time.time() - t0,
                       error='timeout: more than 90 minutes' if rc == 'timeout' else f'exit code {rc}'), open(path, 'w'))
        with open(log_dir + 'failures.log', 'a') as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {label}: {rc} ({time.time() - t0:.0f}s)\n")
    with open(log_dir + 'train.log', 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {label} rc={rc} {time.time() - t0:.0f}s\n")


def worker(gpu):
    for d in (RUNS, CLAIMS, X2.RUNS, X2.CLAIMS):
        os.makedirs(d, exist_ok=True)
    env = dict(os.environ, RS_EASE_GPU='1', RS_GPU_ID=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='4',
               MKL_NUM_THREADS='4', RS_TMP_DATASET=f'temp_gpuw{gpu}')
    _, exp2_ease = X2.queues()
    while True:
        if os.path.exists(OUT + 'STOP'):
            return
        # CPU budget (2026-12-09): the second GPU worker waits until the Experiment 3 predictors are done
        if gpu == 1 and not all(os.path.exists(OUT + f'{d}.json') for d in DATASETS):
            time.sleep(120)
            continue
        job = None
        pending3 = [j for j in JOBS if not os.path.exists(RUNS + f'{j[0]}__q{j[1]}__{j[2]}.json')]
        for ds, q, m in pending3:
            if os.path.exists(OUT + f'rewired/{ds}__q{q}.pkl') and os.path.exists(OUT + f'{ds}.json') \
                    and claim(CLAIMS, f'{ds}__q{q}__{m}'):
                job = ('exp3', ds, q, m)
                break
        if job is None:
            for ds, cond, m in exp2_ease:
                if not os.path.exists(X2.RUNS + f'{ds}__{cond}__{m}.json') and claim(X2.CLAIMS, f'{ds}__{cond}__{m}'):
                    job = ('exp2', ds, cond, m)
                    break
        if job is None:
            if pending3:
                time.sleep(60)
                continue
            return
        if job[0] == 'exp3':
            _, ds, q, m = job
            execute([sys.executable, 'exp3_train.py', 'one', ds, str(q), m], RUNS + f'{ds}__q{q}__{m}.json', env,
                    f'gpu{gpu} exp3 {ds} q={q} {m}', OUT, dict(dataset=ds, q=q, model=m))
        else:
            _, ds, cond, m = job
            execute([sys.executable, 'exp2_train.py', 'one', ds, cond, m], X2.RUNS + f'{ds}__{cond}__{m}.json', env,
                    f'gpu{gpu} {ds} {cond} {m}', X2.OUT, dict(dataset=ds, condition=cond, model=m))


if __name__ == '__main__':
    if sys.argv[1] == 'one':
        run_one(*sys.argv[2:5])
    else:
        worker(int(sys.argv[2]))
