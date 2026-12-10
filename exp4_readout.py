"""
EXPLORATORY (requested 2026-12-10): readouts and the role of the spectral correction, on the C6 splits
(seed-0 training matrix M, binary; p = 0.1 removal, seeds 0..4, the same removed sets as C6), 30 datasets.
No model training.

SVD of M_R (svds, fixed start vector), plain singular values s and corrected s~ (library formula), giving
  plain M_s = U S V',  corrected M~ = U S~ V',  correction only M_c = U (S~ - S) V'.
A (k = 50)  error readout on the removed entries (true value 1): RMSE(1 - M~);
            recovery readout: C6 recovery of M~ (top L_u among items not in M_R).
            References: none; plain rank-50 SVD of M_R (error: RMSE(1 - M_s); recovery: recovery of M_s);
            most-popular (error: RMSE(1 - popularity scaled to [0, 1] by the maximum item count in M_R);
            recovery: most-popular recovery). Referenced forms: error ratio RMSE(M~) / RMSE(reference)
            (as normalised RMSE_SC), recovery log ratio log(recovery(M~) / recovery(reference)) (as C6-gain).
B           recovery of plain, corrected, correction only and most-popular at k in {50, 200} (k = 1000 and
            full spectrum only after a timing estimate); gains = log ratio to most-popular.
            Relocation variant (k = 50): the removed entries are moved to random cells empty in M (as in the
            paper's perturbation); SVD of the perturbed matrix M_P, correction with Delta M = M - M_P; ranking
            among items not in M_P.
  nice -n 19 python exp4_readout.py run [procs] [k ...]   |   python exp4_readout.py report
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

import exp1_study as S
import exp1_study_analysis as A
import exp4_c67 as C
import exp4_internal as I

OUT = 'results/exp4/readout/'


def pred_at(U, s, Vt, rows, cols):
    return np.einsum('ij,j,ij->i', U[rows], s, Vt[:, cols].T)


def recov_set(M_cand, Rm, U, s, st, Vt, pop):
    plain = C.recovery(M_cand, Rm, lambda uu: (U[uu] * s) @ Vt)
    corr = C.recovery(M_cand, Rm, lambda uu: (U[uu] * st) @ Vt)
    conly = C.recovery(M_cand, Rm, lambda uu: (U[uu] * (st - s)) @ Vt)
    mp = C.recovery(M_cand, Rm, lambda uu: np.tile(pop - np.arange(len(pop)) * 1e-9, (len(uu), 1)))
    return dict(plain=plain, corrected=corr, correction_only=conly, mostpop=mp)


def one(M, rep, k_req, relocate=False):
    rng = np.random.RandomState(rep)
    M_R, (Rm,) = C.split(M, rng, 1)                       # identical to the C6 split of this seed
    k = min(k_req, int(min(M.shape) / 4)) if k_req != 'full' else min(M.shape)
    if relocate:
        r, c = Rm.nonzero()
        occupied = set(zip(*M.nonzero()))
        rr = np.random.RandomState(1000 + rep)
        new = []
        while len(new) < len(r):
            cand = (rr.randint(0, M.shape[0]), rr.randint(0, M.shape[1]))
            if cand not in occupied:
                occupied.add(cand); new.append(cand)
        new = np.array(new)
        M_P = (M_R + csr_matrix((np.ones(len(new)), (new[:, 0], new[:, 1])), shape=M.shape)).tocsr()
        base = M_P
    else:
        base = M_R
    if k_req == 'full':
        U, s, Vt = np.linalg.svd(base.toarray(), full_matrices=False)
    else:
        U, s, Vt = C.svd(base, k)
    st = C.corrected(M, base, s, Vt)
    pop = np.asarray(M_R.sum(axis=0)).ravel()
    out = dict(k=k, **recov_set(base, Rm, U, s, st, Vt, pop))
    if not relocate and k_req == 50:
        rr, cc = Rm.nonzero()
        out['rmse_corrected'] = float(np.sqrt(np.mean((1 - pred_at(U, st, Vt, rr, cc)) ** 2)))
        out['rmse_plain'] = float(np.sqrt(np.mean((1 - pred_at(U, s, Vt, rr, cc)) ** 2)))
        out['rmse_mostpop'] = float(np.sqrt(np.mean((1 - pop[cc] / pop.max()) ** 2)))
    return out


def job(args):
    ds, ks = args
    os.makedirs(OUT, exist_ok=True)
    M = C.matrix(pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train'])
    for k in ks:
        tag = f'k{k}' if k != 'reloc50' else 'reloc_k50'
        path = OUT + f'{ds}__{tag}.json'
        if os.path.exists(path):
            continue
        t0 = time.time()
        reps = [one(M, rep, 50 if k == 'reloc50' else (k if k == 'full' else int(k)), relocate=(k == 'reloc50'))
                for rep in C.REPS]
        json.dump(dict(dataset=ds, k=k, shape=list(M.shape), reps=reps, seconds=time.time() - t0), open(path, 'w'), indent=1)
        print(ds, k, f'{time.time() - t0:.0f}s', flush=True)


def report():
    fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
    main = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0).index
    def load(tag):
        rows = {}
        for d in I.DS:
            p = OUT + f'{d}__{tag}.json'
            if os.path.exists(p):
                rows[d] = json.load(open(p))
        return rows
    cell = lambda r: f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')
    k50 = load('k50')
    print(f'EXPLORATORY. Readouts on the C6 splits (5 splits, p = 0.1), seed-0 matrices; {len(k50)} datasets at k = 50.\n')
    V = {}
    for d, r in k50.items():
        R = pd.DataFrame(r['reps'])
        V[d] = {'error: none  RMSE(1 - M~)': R.rmse_corrected.mean(),
                'error: / plain SVD': (R.rmse_corrected / R.rmse_plain).mean(),
                'error: / most-popular': (R.rmse_corrected / R.rmse_mostpop).mean(),
                'recovery: none': R.corrected.mean(),
                'recovery: log(/ plain SVD)': np.log(R.corrected / R.plain).mean(),
                'recovery: log(/ most-popular) = C6-gain': np.log(R.corrected / R.mostpop).mean()}
    V = pd.DataFrame(V).T
    X = fu[[A.PRIMARY]].join(V)
    print('A. Spearman with the primary target (6 combinations)\n')
    print(pd.DataFrame([dict(readout=c, n30=cell(A.corr(X, c, A.PRIMARY)[0]), n20=cell(A.corr(X.loc[main], c, A.PRIMARY)[0]))
                        for c in V.columns]).to_markdown(index=False))
    print('\nB. Recovery by component; gain = log(recovery / most-popular), Spearman with the target\n')
    rows, per = [], []
    for tag in ['k50', 'k200', 'k1000', 'kfull', 'reloc_k50']:
        Ld = load(tag)
        if not Ld:
            continue
        G = {}
        for d, r in Ld.items():
            R = pd.DataFrame(r['reps'])
            G[d] = {f'{c}': R[c].mean() for c in ['plain', 'corrected', 'correction_only', 'mostpop']}
            per.append(dict(dataset=d, setting=tag, k=r['reps'][0]['k'], **G[d]))
        G = pd.DataFrame(G).T
        Y = fu[[A.PRIMARY]].join(G, how='inner')
        for c in ['plain', 'corrected', 'correction_only']:
            Y[f'g_{c}'] = np.log(Y[c] / Y.mostpop)
            rows.append(dict(setting=tag, component=c, n=len(Y), gain_vs_target=cell(A.corr(Y, f'g_{c}', A.PRIMARY)[0]),
                             n20=cell(A.corr(Y[Y.index.isin(main)], f'g_{c}', A.PRIMARY)[0]) if Y.index.isin(main).sum() >= 4 else ''))
    print(pd.DataFrame(rows).to_markdown(index=False))
    P = pd.DataFrame(per)
    print('\nPer dataset recovery (mean over 5 splits):\n')
    print(P.pivot_table(index='dataset', columns='setting', values=['plain', 'corrected', 'correction_only', 'mostpop']).round(4).to_markdown())
    V.to_csv('results/exp4/readout_A.csv'); P.to_csv('results/exp4/readout_B.csv', index=False)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        procs = int(sys.argv[2]); ks = sys.argv[3:] or ['50', '200', 'reloc50']
        with Pool(procs) as p:
            p.map(job, [(d, ks) for d in I.DS], chunksize=1)
    else:
        report()
