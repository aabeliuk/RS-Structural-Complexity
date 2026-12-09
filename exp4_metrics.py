"""
Experiment 4 (EXP4_DESIGN.md), Phase 1: candidate metrics on the 20 main datasets (seed-0 instance).
No model training. Nothing is computed on the 10 added datasets.

Perturbation: the main-study call analytical_structural_perturbation_v2 (binary, p = 0.1, alpha = 0,
k = 50 capped at min(n, m) / 4, 5 iterations, seed 42 inside the library). compute_perturbation_impact is
wrapped (recording only) to keep, per iteration, the top-k SVD of the perturbed matrix M_P (U_P, s_P,
V_P). The top-k SVD of the unperturbed matrix X (U, s, V) is computed once (svds, fixed start vector).
  C1  S(X)    = mean over iterations of (1/k) ||V^T V_P||_F^2        (left variant: U instead of V)
  C2  S(M) - S(M_null)
  C3  RMSE_SC_norm(M_null) - RMSE_SC_norm(M)                          (library value, as in the main study)
  C4  EV(M) - EV(M_null), EV(X) = sum of the top-k s^2 / ||X||_F^2
  C5  mean over iterations of 1 - cos(s[2..k], s_P[2..k])            (on M)
k = 20 variants for C1 and C2 use a second library call with n_components = 20.
M_null = the Experiment 3 rewired file at q = 1 (results/exp3/rewired/<ds>__q1.pkl).
  nice -n 19 python exp4_metrics.py run [procs]   |   python exp4_metrics.py check   |   python exp4_metrics.py report
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

import exp1_rerun as E
import exp1_study as S

OUT = 'results/exp4/'
DATASETS = ['Amazon_Books', 'Amazon_Grocery_and_Gourmet_Food', 'Amazon_Movies_and_TV', 'BeerAdvocate', 'Behance',
            'DianPing', 'Food', 'GoodReads', 'RateBeer', 'RentTheRunway', 'Twitch-100k', 'anime', 'book-crossing',
            'lastfm', 'ml-1m', 'netflix', 'pinterest', 'steam', 'yahoo-music', 'yelp2022']


def topk(R, k):
    U, s, Vt = svds(R.astype(float), k=k, v0=np.random.RandomState(0).rand(min(R.shape)))
    o = np.argsort(s)[::-1]
    return U[:, o], s[o], Vt[o].T


def measure(tr, k):
    has_ts = 'timestamp' in tr.columns and tr.timestamp.notna().all()
    base = tr[['user_id', 'item_id'] + (['timestamp'] if has_ts else [])].copy().assign(rating=1.0)
    rec, orig = [], E.exp1.compute_perturbation_impact

    def recording(M, M_P, n_components, *a, **kw):
        out = orig(M, M_P, n_components, *a, **kw)
        (U_P, _, Vt_P), Sigma, _ = out
        rec.append((M, U_P, np.asarray(Sigma.diagonal(), float), Vt_P.T))
        return out
    E.exp1.compute_perturbation_impact = recording
    try:
        rmse, sd_rmse, d, sd_d, svd, sd_svd, _, _ = E.exp1.analytical_structural_perturbation_v2(
            base, p=0.1, n_iterations=5, n_components=k, alpha=0.0, time_sampling=False)
    finally:
        E.exp1.compute_perturbation_impact = orig
    M = rec[0][0]
    kk = rec[0][2].shape[0]                      # effective k (library cap)
    U, s, V = topk(M, kk)
    S_right, S_left, c5 = [], [], []
    for _, U_P, s_P, V_P in rec:
        o = np.argsort(s_P)[::-1]
        U_P, s_P, V_P = U_P[:, o], s_P[o], V_P[:, o]
        S_right.append(np.linalg.norm(V.T @ V_P) ** 2 / kk)
        S_left.append(np.linalg.norm(U.T @ U_P) ** 2 / kk)
        a, b = s[1:], s_P[1:]
        c5.append(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    fro2 = float(M.multiply(M).sum())
    return dict(k=kk, sc_rmse_norm=float(rmse / svd), sd_sc_rmse_norm=float(sd_rmse / svd), svd_rmse=float(svd),
                S_right=float(np.mean(S_right)), S_left=float(np.mean(S_left)), C5=float(np.mean(c5)),
                EV=float((s ** 2).sum() / fro2), S_right_iter=S_right, S_left_iter=S_left, C5_iter=c5)


def job(ds):
    path = OUT + f'{ds}.json'
    if os.path.exists(path):
        return
    null_path = f'results/exp3/rewired/{ds}__q1.pkl'
    if not os.path.exists(null_path) or not os.path.exists(f'results/exp3/{ds}.json'):
        print(ds, 'null file not ready', flush=True)
        return
    sp = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))
    null = pd.read_pickle(null_path)
    t0 = time.time()
    res = dict(dataset=ds)
    for name, tr in [('M', sp['train']), ('null', null)]:
        for k in (50, 20):
            res[f'{name}_k{k}'] = measure(tr, k)
    res['seconds'] = time.time() - t0
    json.dump(res, open(path, 'w'), indent=1)
    print(ds, f"{res['seconds']:.0f}s", flush=True)


def run(procs):
    os.makedirs(OUT, exist_ok=True)
    while True:
        todo = [d for d in DATASETS if not os.path.exists(OUT + f'{d}.json')]
        if not todo:
            return
        ready = [d for d in todo if os.path.exists(f'results/exp3/{d}.json')]
        if ready:
            with Pool(procs) as p:
                p.map(job, ready, chunksize=1)
        else:
            time.sleep(120)


def check(ds='lastfm'):
    """Step 2: normalised RMSE_SC through the Experiment 4 code path vs the stored main-study value."""
    sp = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))
    r = measure(sp['train'], 50)
    st = pd.read_csv('results/exp1_study/instances.csv').set_index('instance').loc[f'{ds}__b400k_s0', 'sc_rmse_norm_binary']
    print(f'{ds}: Experiment 4 path {r["sc_rmse_norm"]!r}, stored {st!r}, |difference| {abs(r["sc_rmse_norm"] - st):.1e}')
    return r


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'run':
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif cmd == 'check':
        check(*(sys.argv[2:3]))
