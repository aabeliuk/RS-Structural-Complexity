"""
Experiment 1 study, steps 3 and 5: run queue for the full runs.
Order: main run (20 datasets), then additions (7), then arm 1 (full size); within each group,
instances by catalog size, largest first; all models of an instance before the next instance.
Models: the 16 that survived the timing run (EXP1_DEVIATIONS.md, 2026-12-05).
One process per (instance, model), each limited to 90 minutes (EXP1_DESIGN.md clarification 2);
a timeout is a failure of that model on that instance, logged with its time.
Workers (one per GPU) claim tasks atomically (mkdir), so the queue is shared and resumable:
a task is skipped if its JSON exists (any status). A STOP file stops workers before the next claim.

Usage: python exp1_study_queue.py worker <gpu>      |   python exp1_study_queue.py watch
"""
import json
import os
import subprocess
import sys
import time

import pandas as pd

from exp1_study import ADDITIONS, ADDITIONS2, OUT

MODELS = ['ItemKNN', 'BPR', 'DMF', 'ENMF', 'NeuMF', 'CDAE', 'EASE', 'SpectralCF', 'NGCF', 'LightGCN', 'SGL',
          'SimpleX', 'MultiDAE', 'MultiVAE', 'RecVAE', 'NCEPLRec']
RUNS = OUT + 'runs/'
CLAIMS = OUT + 'claims/'
STOP = OUT + 'STOP'
LIMIT = 5400
LOG = OUT + 'queue.log'


def instances():
    inst = pd.read_csv(OUT + 'instances.csv')
    inst = inst[~inst.excluded & inst.arm.isin(['study', 'arm1'])]
    groups = [inst[(inst.arm == 'study') & ~inst.dataset.isin(ADDITIONS + ADDITIONS2)],
              inst[(inst.arm == 'study') & inst.dataset.isin(ADDITIONS)],
              inst[(inst.arm == 'study') & inst.dataset.isin(ADDITIONS2)],      # second extension
              inst[inst.arm == 'arm1']]
    return [(g, r.instance) for g, d in zip(['main', 'additions', 'additions2', 'arm1'], groups)
            for _, r in d.sort_values(['items', 'instance'], ascending=[False, True]).iterrows()]


def log(msg):
    with open(LOG, 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {msg}\n")


def worker(gpu):
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(CLAIMS, exist_ok=True)
    env = dict(os.environ, RS_TMP_DATASET=f'temp_study_q{gpu}', RS_GPU_ID=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    for group, inst in instances():
        for m in MODELS:
            if os.path.exists(STOP):
                log(f'gpu{gpu} STOP file found, exiting')
                return
            path = RUNS + f'{inst}__{m}.json'
            if os.path.exists(path):
                continue
            try:
                os.mkdir(CLAIMS + f'{inst}__{m}')
            except FileExistsError:
                continue
            t0 = time.time()
            with open(OUT + f'queue_gpu{gpu}.out', 'a') as out:
                p = subprocess.Popen([sys.executable, 'exp1_study.py', 'train', inst, '--models', m, '--runs-dir', RUNS],
                                     env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    rc = p.wait(timeout=LIMIT)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, 9)
                    p.wait()
                    rc = 'timeout'
            wall = time.time() - t0
            if rc == 'timeout':
                with open(path, 'w') as f:
                    json.dump(dict(instance=inst, model=m, status='failed', error=f'timeout: more than 90 minutes',
                                   seconds=wall, group=group), f, indent=1)
                with open(OUT + 'failures.log', 'a') as f:
                    f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {inst} {m}: timeout, more than 90 minutes "
                            f"({wall:.0f}s)\n")
            elif not os.path.exists(path):        # crashed before writing its JSON
                with open(path, 'w') as f:
                    json.dump(dict(instance=inst, model=m, status='failed', error=f'process exit code {rc}',
                                   seconds=wall, group=group), f, indent=1)
                with open(OUT + 'failures.log', 'a') as f:
                    f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {inst} {m}: process exit code {rc} ({wall:.0f}s)\n")
            log(f'gpu{gpu} {group} {inst} {m} rc={rc} wall={wall:.0f}s')
    log(f'gpu{gpu} queue finished')


def complete(inst):
    return all(os.path.exists(RUNS + f'{inst}__{m}.json') for m in MODELS)


def watch(threshold_h=36, after=10):
    """After `after` complete main-run instances: projected main-run total wall time on 2 GPUs =
    elapsed + remaining estimate (interpolated estimate scaled by observed / estimated time on the
    completed instances). STOP if above the threshold."""
    sys.path.insert(0, '.')
    import exp1_study_projection as P
    main = [i for g, i in instances() if g == 'main']
    while sum(complete(i) for i in main) < after:
        time.sleep(300)
    done = [i for i in main if complete(i)]
    obs = est_done = est_left = 0.0
    inst = P.st.set_index('instance')
    for i in main:
        e = sum(P.est(m, inst.loc[i, 'items'], inst.loc[i, 'rows']) for m in MODELS)
        if i in done:
            est_done += e
            obs += sum(json.load(open(RUNS + f'{i}__{m}.json')).get('seconds', 0) for m in MODELS)
        else:
            est_left += e
    ratio = obs / est_done
    t_start = min(os.path.getmtime(CLAIMS + d) for d in os.listdir(CLAIMS))
    elapsed = time.time() - t_start
    proj = elapsed + est_left * ratio / 2
    msg = (f'PROJECTION after {len(done)} complete main instances: elapsed {elapsed / 3600:.1f} h, observed/estimated '
           f'{ratio:.2f}, remaining {est_left * ratio / 2 / 3600:.1f} h on 2 GPUs, main-run total {proj / 3600:.1f} h '
           f'(threshold {threshold_h} h)')
    log(msg)
    print(msg, flush=True)
    if proj > threshold_h * 3600:
        open(STOP, 'w').write(msg + '\n')
        log('STOP written: projection above threshold')
        print('STOP written', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'worker':
        worker(int(sys.argv[2]))
    elif sys.argv[1] == 'watch':
        watch()
    elif sys.argv[1] == 'list':
        for g, i in instances():
            print(g, i)
