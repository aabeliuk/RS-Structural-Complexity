"""
Experiment 4, amendment of 2026-12-09: candidates C6 and C7 (Lü et al. 2015), Phase 1 on the 20 main
datasets (seed-0 training matrix M, binary). No model training; nothing on the 10 added datasets.

Removal of p = 0.1 of the entries (no relocation), 5 seeded repetitions (seeds 0..4), averaged.
SVD: svds with a fixed start vector, k = min(k_req, min(n, m) / 4) (main-study cap). Singular-value
correction: the library formula of compute_perturbation_impact applied to that SVD,
  sigma_tilde_j = sqrt(sigma_j^2 + v_j^T (M^T M - M_R^T M_R) v_j)
(checked against the library function: check()).
C6  M_tilde = U diag(sigma_tilde) V^T from the SVD of M_R. For each user with removed entries, rank all
    items the user does not have in M_R by M_tilde; recovered = removed items of the user in the top L_u
    (L_u = number removed for the user). sigma_c = total recovered / total removed. Most-popular: the
    same with items ranked by their column sums in M_R (ties by column index). C6-gain =
    log(sigma_c / sigma_c(most-popular)). Secondary: uncorrected sigma; k = 200.
C7  Two disjoint removal sets A, B of p = 0.1 each; SVD of M_AB (both removed); correction vectors
    d_A = sigma_tilde(M_AB + A) - sigma, d_B likewise; C7 = Pearson(d_A, d_B); also cosine.
  nice -n 19 python exp4_c67.py run [procs]   |   python exp4_c67.py check
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

import exp1_rerun as E
import exp1_study as S

OUT = 'results/exp4/c67/'
DATASETS = ['Amazon_Books', 'Amazon_Grocery_and_Gourmet_Food', 'Amazon_Movies_and_TV', 'BeerAdvocate', 'Behance',
            'DianPing', 'Food', 'GoodReads', 'RateBeer', 'RentTheRunway', 'Twitch-100k', 'anime', 'book-crossing',
            'lastfm', 'ml-1m', 'netflix', 'pinterest', 'steam', 'yahoo-music', 'yelp2022']
P, REPS = 0.1, [0, 1, 2, 3, 4]


def matrix(tr):
    M, _, _ = E.exp1.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    return M.astype(np.float64).tocsr()


def svd(X, k):
    U, s, Vt = svds(X, k=k, v0=np.random.RandomState(0).rand(min(X.shape)))
    o = np.argsort(s)[::-1]
    return U[:, o], s[o], Vt[o]


def corrected(M_full, M_part, s, Vt):
    """Library formula: sigma_tilde from the SVD of M_part, Delta M = M_full - M_part."""
    A, B = M_full @ Vt.T, M_part @ Vt.T
    d = np.diag(A.T @ A - B.T @ B)
    return np.sqrt(s ** 2 + d)


def split(M, rng, n_sets):
    r, c = M.nonzero()
    perm = rng.permutation(len(r))
    m = int(round(P * len(r)))
    sets = [perm[i * m:(i + 1) * m] for i in range(n_sets)]
    keep = np.ones(len(r), bool)
    for s_ in sets:
        keep[s_] = False
    mk = lambda idx: csr_matrix((np.ones(len(idx)), (r[idx], c[idx])), shape=M.shape)
    return mk(np.flatnonzero(keep)), [mk(s_) for s_ in sets]


def recovery(M_R, removed, scores_fn, chunk=2000):
    """Total removed items recovered in the per-user top L_u among items not in M_R."""
    users = np.flatnonzero(np.diff(removed.indptr))
    hit = 0
    for s in range(0, len(users), chunk):
        uu = users[s:s + chunk]
        sc = scores_fn(uu)
        sc[M_R[uu].nonzero()] = -np.inf
        for j, u in enumerate(uu):
            rem = removed.indices[removed.indptr[u]:removed.indptr[u + 1]]
            L = len(rem)
            top = np.argpartition(-sc[j], L - 1)[:L] if L < sc.shape[1] else np.arange(sc.shape[1])
            hit += np.isin(rem, top).sum()
    return hit / removed.nnz


def c6(M, k_req, rng):
    M_R, (Rm,) = split(M, rng, 1)
    k = min(k_req, int(min(M.shape) / 4))
    U, s, Vt = svd(M_R, k)
    st = corrected(M, M_R, s, Vt)
    pop = np.asarray(M_R.sum(axis=0)).ravel()
    mp_score = pop - np.arange(M.shape[1]) * 1e-9                       # ties by column index
    out = dict(k=k,
               sigma_c=recovery(M_R, Rm, lambda uu: (U[uu] * st) @ Vt),
               sigma_c_uncorrected=recovery(M_R, Rm, lambda uu: (U[uu] * s) @ Vt),
               sigma_c_mostpop=recovery(M_R, Rm, lambda uu: np.tile(mp_score, (len(uu), 1))))
    return out


def c7(M, rng, k_req=50):
    M_AB, (A, B) = split(M, rng, 2)
    k = min(k_req, int(min(M.shape) / 4))
    _, s, Vt = svd(M_AB, k)
    dA = corrected(M_AB + A, M_AB, s, Vt) - s
    dB = corrected(M_AB + B, M_AB, s, Vt) - s
    return dict(pearson=float(np.corrcoef(dA, dB)[0, 1]), cosine=float(dA @ dB / (np.linalg.norm(dA) * np.linalg.norm(dB))))


def job(ds):
    path = OUT + f'{ds}.json'
    if os.path.exists(path):
        return
    M = matrix(pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train'])
    t0 = time.time()
    res = dict(dataset=ds, reps=[])
    for rep in REPS:
        r = {}
        for kreq in (50, 200):
            x = c6(M, kreq, np.random.RandomState(rep))                # same removal set for k = 50 and 200
            r.update({f'{key}_k{kreq}': v for key, v in x.items()})
        r.update({f'C7_{key}': v for key, v in c7(M, np.random.RandomState(100 + rep)).items()})
        res['reps'].append(r)
    res['seconds'] = time.time() - t0
    json.dump(res, open(path, 'w'), indent=1, default=float)
    print(ds, f"{res['seconds']:.0f}s", flush=True)


def check(ds='lastfm'):
    """The correction formula reproduces the library's compute_perturbation_impact (same SVD input)."""
    M = matrix(pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train'])
    M_R, _ = split(M, np.random.RandomState(0), 1)
    (_, st_lib, Vt_lib), Sigma, _ = E.exp1.compute_perturbation_impact(M.astype('float32'), M_R.astype('float32'), 50)
    s_lib = np.asarray(Sigma.diagonal(), float)
    o = np.argsort(s_lib)[::-1]
    mine = corrected(M, M_R, s_lib[o], Vt_lib[o].astype(float))
    print(f'{ds}: max |sigma_tilde (this code) - sigma_tilde (library)| = {np.abs(mine - np.asarray(st_lib, float)[o]).max():.2e} '
          f'(relative to max sigma_tilde {np.asarray(st_lib).max():.2f})')


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check()
    else:
        os.makedirs(OUT, exist_ok=True)
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as p:
            p.map(job, DATASETS, chunksize=1)
