"""
Experiment 4, second amendment (2026-12-09): exploratory variants, 20 main datasets only.
Same removal sets as exp4_c67.py (C7: seeds 100..104; C6: seeds 0..4).
1. C7 variants at k = 50 and k = 200 (cap min(n, m) / 4): Pearson and Spearman of the correction vectors
   d_A, d_B; Pearson and Spearman of the relative corrections d / sigma; each also excluding the first
   component.
2. C6 full spectrum, datasets with min(n_users, n_items) <= 6,000: full SVD of M_R (dense, all
   min(n, m) components), corrected singular values for all components (same formula), recovery and its
   gain over most-popular; also the recovery without the correction (at full rank the uncorrected
   reconstruction equals M_R, so all unobserved items score about 0 and the ranking is set by rounding).
  nice -n 19 python exp4_variants.py run [procs]
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import spearmanr

import exp1_study as S
import exp4_c67 as C

OUT = 'results/exp4/variants/'


def c7_variants(M, rng, k_req):
    M_AB, (A, B) = C.split(M, rng, 2)
    k = min(k_req, int(min(M.shape) / 4))
    _, s, Vt = C.svd(M_AB, k)
    dA = C.corrected(M_AB + A, M_AB, s, Vt) - s
    dB = C.corrected(M_AB + B, M_AB, s, Vt) - s
    out = {'k': k}
    for tag, sl in [('all', slice(None)), ('no_first', slice(1, None))]:
        a, b, ss = dA[sl], dB[sl], s[sl]
        out[f'pearson_{tag}'] = float(np.corrcoef(a, b)[0, 1])
        out[f'spearman_{tag}'] = float(spearmanr(a, b)[0])
        out[f'rel_pearson_{tag}'] = float(np.corrcoef(a / ss, b / ss)[0, 1])
        out[f'rel_spearman_{tag}'] = float(spearmanr(a / ss, b / ss)[0])
    return out


def c6_full(M, rng):
    M_R, (Rm,) = C.split(M, rng, 1)
    D = M_R.toarray()
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    st = C.corrected(M, M_R, s, Vt)
    pop = np.asarray(M_R.sum(axis=0)).ravel()
    mp = pop - np.arange(M.shape[1]) * 1e-9
    return dict(rank=len(s),
                sigma_c=C.recovery(M_R, Rm, lambda uu: (U[uu] * st) @ Vt),
                sigma_c_uncorrected=C.recovery(M_R, Rm, lambda uu: (U[uu] * s) @ Vt),
                sigma_c_mostpop=C.recovery(M_R, Rm, lambda uu: np.tile(mp, (len(uu), 1))))


def job(ds):
    path = OUT + f'{ds}.json'
    if os.path.exists(path):
        return
    M = C.matrix(pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train'])
    t0 = time.time()
    res = dict(dataset=ds, shape=list(M.shape), c7=[], c6_full=[])
    for rep in C.REPS:
        res['c7'].append({f'k{k}': c7_variants(M, np.random.RandomState(100 + rep), k) for k in (50, 200)})
        if min(M.shape) <= 6000:
            res['c6_full'].append(c6_full(M, np.random.RandomState(rep)))
    res['seconds'] = time.time() - t0
    json.dump(res, open(path, 'w'), indent=1)
    print(ds, f"{res['seconds']:.0f}s", flush=True)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as p:
        p.map(job, C.DATASETS, chunksize=1)
