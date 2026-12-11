"""
EXPLORATORY, Part B (requested 2026-12-11): role of the spectral correction across ranks, 20 main datasets,
relocation off, pooled recall (R1mic), log ratio to popularity.
Draws: the Phase 1 draws exactly (np.random.seed(42), 10 draws of int(p * nnz) removed entries with
np.random.choice; the k = 50 SVD is computed at the same point of the random stream as in Phase 1, and the
random state is saved and restored around the other ranks so the draws do not change).
Per draw and k: SVD of M_P (library compute_perturbation_impact for k = 50, 200, 1000, each capped at
min(n, m) / 4; full spectrum = dense numpy SVD of M_P with the same correction formula, only where
min(n, m) <= 6000); recovery (pooled) of plain U S V', corrected U S~ V', correction only U (S~ - S) V', and
item popularity; gains = log(recovery / popularity recovery).
  nice -n 19 python exp4_partB.py run <procs> <k...>  |  python exp4_partB.py time <dataset> <k>  |  report
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import exp1_rerun as E
import exp1_study as S
import exp1_study_analysis as A
import exp4_c67 as C

SP = E.exp1
OUT = 'results/exp4/partB/'
MAIN = C.DATASETS
N_DRAWS, P = 10, 0.1


def pooled(M_P, R_nz, U, Vt, sig, pop, chunk=1500):
    rem = {}
    for r, c in R_nz:
        rem.setdefault(int(r), []).append(int(c))
    users = np.array(sorted(rem))
    jit = pop + np.random.RandomState(0).rand(len(pop)) * 1e-6
    hits = {n: 0 for n in list(sig) + ['pop']}
    for s0 in range(0, len(users), chunk):
        uu = users[s0:s0 + chunk]
        mask = M_P[uu].toarray() > 0
        for n in hits:
            sc = (U[uu] * sig[n]) @ Vt if n != 'pop' else np.tile(jit, (len(uu), 1))
            sc = np.where(mask, -np.inf, sc)
            for j, u in enumerate(uu):
                items = rem[u]
                top = np.argpartition(-sc[j], len(items) - 1)[:len(items)]
                hits[n] += np.isin(items, top).sum()
    return {n: h / len(R_nz) for n, h in hits.items()}


def svd_at(M, M_P, k):
    if k == 'full':
        U, s, Vt = np.linalg.svd(M_P.toarray().astype(float), full_matrices=False)
        st = C.corrected(M.astype(float), M_P.astype(float), s, Vt)
        return U, s, st, Vt, len(s)
    kk = min(int(k), int(min(M.shape) / 4))
    (U, st, Vt), Sigma, _ = SP.compute_perturbation_impact(M, M_P, kk, timing_flag=False)
    return U, np.asarray(Sigma.diagonal(), float), np.asarray(st, float), Vt, kk


def run(ds, ks, n_draws=N_DRAWS, full_ok=True):
    """All requested ranks in one pass; k = 50 is always computed first in each draw, at the same point of the
    random stream as in Phase 1; the random state is restored after every other rank."""
    assert ds in MAIN
    tr = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train']
    M, _, _ = SP.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    M = M.astype('float32').tocsr()
    ks = [50] + [k for k in ks if k != 50 and (k != 'full' or (full_ok and min(M.shape) <= 6000))]
    np.random.seed(42)
    nonzero = np.array(list(zip(M.nonzero()[0], M.nonzero()[1])))
    num = int(P * len(nonzero))
    out = {str(k): [] for k in ks}
    secs = {str(k): 0.0 for k in ks}
    for d in range(n_draws):
        sel = np.random.choice(nonzero.shape[0], num, replace=False)
        R_nz = nonzero[sel]
        M_P = M.tolil()
        for a in R_nz:
            M_P[a[0], a[1]] = 0
        M_P = M_P.tocsr(); M_P.eliminate_zeros()
        pop = np.asarray(M_P.sum(axis=0)).ravel().astype(float)
        for k in ks:
            state = np.random.get_state()
            t0 = time.time()
            U, s, st, Vt, kk = svd_at(M, M_P, k)
            if k != 50:
                np.random.set_state(state)
            rec = pooled(M_P, R_nz, U, Vt, {'plain': s, 'corrected': st, 'correction_only': st - s}, pop)
            secs[str(k)] += time.time() - t0
            out[str(k)].append(dict(k=kk, **rec))
    return out, secs, list(M.shape)


def job(args):
    ds, ks = args
    todo = [k for k in ks if not os.path.exists(OUT + f'{ds}__k{k}.json')]
    if not todo:
        return
    out, secs, shape = run(ds, todo)
    for k in out:
        p = OUT + f'{ds}__k{k}.json'
        if (k == '50' and 50 not in todo) or os.path.exists(p):
            continue
        json.dump(dict(dataset=ds, k=k, shape=shape, draws=out[k], seconds=secs[k]), open(p, 'w'), indent=1)
        print(ds, k, f"{secs[k]:.0f}s", flush=True)


FULL_OK = {}


def shapes():
    sh = {}
    for d in MAIN:
        tr = pickle.load(open(S.SPLITS + f'{d}__b400k_s0.pkl', 'rb'))['train']
        sh[d] = (tr.user_id.nunique(), tr.item_id.nunique())
    return sh


def report():
    fu = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0)
    cell = lambda r: f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')
    rows, per = [], []
    for k in ['50', '200', '1000', 'full']:
        G = {}
        for d in MAIN:
            p = OUT + f'{d}__k{k}.json'
            if not os.path.exists(p):
                continue
            j = json.load(open(p))
            D = pd.DataFrame(j['draws'])
            G[d] = dict(k_eff=int(D.k.iloc[0]), **{c: D[c].mean() for c in ['plain', 'corrected', 'correction_only', 'pop']},
                        **{f'gain_{c}': np.log(D[c] / D['pop']).mean() for c in ['plain', 'corrected', 'correction_only']},
                        seconds=j['seconds'])
            per.append(dict(dataset=d, k=k, **G[d]))
        if not G:
            continue
        X = fu[[A.PRIMARY]].join(pd.DataFrame(G).T.astype(float), how='inner')
        for c in ['plain', 'corrected', 'correction_only']:
            rows.append(dict(k=k, n=len(X), component=c, recovery_mean=X[c].mean(), gain_mean=X[f'gain_{c}'].mean(),
                             gain_vs_target=cell(A.corr(X, f'gain_{c}', A.PRIMARY)[0]),
                             raw_recovery_vs_target=cell(A.corr(X, c, A.PRIMARY)[0])))
    print('EXPLORATORY, Part B. 20 main datasets, relocation off, pooled recall, 10 draws (the Phase 1 draws).\n')
    print(pd.DataFrame(rows).to_markdown(index=False, floatfmt='.4f'))
    P_ = pd.DataFrame(per)
    print('\nPer dataset (recovery, mean over draws):\n')
    print(P_.pivot_table(index='dataset', columns='k', values=['plain', 'corrected', 'correction_only', 'pop', 'k_eff']).round(4).to_markdown())
    P_.to_csv('results/exp4/partB_values.csv', index=False)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'time':
        ds, k = sys.argv[2], sys.argv[3]
        k = k if k == 'full' else int(k)
        t0 = time.time(); out, secs, shape = run(ds, [k], n_draws=1)
        print(ds, k, 'shape', shape, 'one draw:', {kk: round(v) for kk, v in secs.items()}, 's; k_eff', out[str(k)][0]['k'])
    elif cmd == 'run':
        os.makedirs(OUT, exist_ok=True)
        procs, ks = int(sys.argv[2]), [k if k == 'full' else int(k) for k in sys.argv[3:]]
        with Pool(procs) as p:
            p.map(job, [(d, ks) for d in MAIN], chunksize=1)
    else:
        report()
