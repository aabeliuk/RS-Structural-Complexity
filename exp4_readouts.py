"""
EXPLORATORY, PHASE 1 of the readout study (requested 2026-12-10): 20 main datasets only (the code refuses
others). No model training. Seed-0 binary training matrix M, k = 50 (capped at min(n, m) / 4), p = 0.1.

Steps 1-4 of the paper's method, with the library's code: np.random.seed(42); per draw, int(p * nnz) entries
chosen with np.random.choice; relocation off: the entries are removed (M_P = M minus them); relocation on
(alpha = 0 as in the paper): each is moved to a random cell empty in M (sample_zero_forever); SVD of M_P and
corrected singular values sigma~_j = ||M v_j|| (compute_perturbation_impact); M~ = U S~ V'. Correction off:
the plain sigma of M_P in place of sigma~. 10 draws.
Readouts (step 5 replaced), on scores M~ (or the correction-off scores, or item popularity = column sums
of M_P as the reference); the candidates of a user are the items not in M_P:
  R1      per-user recall: share of the user's removed items in the user's top L_u candidates (L_u = number
          removed for the user), averaged over users
  R1mic   the same pooled over users (total recovered / total removed) = the C6 readout as computed in C6
  R2      AUC of the removed entries against an equal-size uniform sample of entries never observed in M
          (and not relocated targets); ties count one half
  R3      Lu et al. form: precision of the global top-L candidate entries (all users), L = number removed
  R4      relocation on only: AUC of the removed entries against the relocated entries
Each raw and as log(readout / the same readout from item popularity). Popularity ties are broken by a
fixed tiny random jitter (seed 0).
  nice -n 19 python exp4_readouts.py run [procs]  |  python exp4_readouts.py report
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import exp1_rerun as E
import exp1_study as S
import exp1_study_analysis as A
import exp4_c67 as C

SP = E.exp1
OUT = 'results/exp4/readouts/'
MAIN = C.DATASETS
N_DRAWS, P, K = 10, 0.1, 50


def auc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def readouts(M, M_P, R_nz, R_z, U, Vt, sigmas, pop, rng):
    """sigmas: {'corrected': s~, 'plain': s}; returns {score: {readout: value}}."""
    n_u, n_i = M.shape
    M_Pc = M_P.tocsr()
    rem = {}
    for r, c in R_nz:
        rem.setdefault(int(r), []).append(int(c))
    users = np.array(sorted(rem))
    L = len(R_nz)
    jitter = np.random.RandomState(0).rand(n_i) * 1e-6
    popj = pop + jitter
    out = {name: dict(r1_hits=[], r1_n=[], top=[]) for name in list(sigmas) + ['pop']}
    chunk = 1500
    for s0 in range(0, len(users), chunk):
        uu = users[s0:s0 + chunk]
        mask = M_Pc[uu].toarray() > 0
        for name in out:
            sc = (U[uu] * sigmas[name]) @ Vt if name != 'pop' else np.tile(popj, (len(uu), 1))
            sc = np.where(mask, -np.inf, sc)
            for j, u in enumerate(uu):
                items = rem[u]
                Lu = len(items)
                top = np.argpartition(-sc[j], Lu - 1)[:Lu]
                out[name]['r1_hits'].append(np.isin(items, top).sum())
                out[name]['r1_n'].append(Lu)
            # global top-L candidates of this chunk (R3)
            flat = sc.ravel()
            m = min(L, flat.size)
            idx = np.argpartition(-flat, m - 1)[:m]
            ru, ci = uu[idx // n_i], idx % n_i
            ispos = np.array([c in set(rem.get(int(u), ())) for u, c in zip(ru, ci)])
            out[name]['top'].append(np.stack([flat[idx], ispos.astype(float)], axis=1))
    # users without removed entries can still contribute to the global top-L (R3): add their candidates
    others = np.setdiff1d(np.arange(n_u), users)
    for s0 in range(0, len(others), chunk):
        uu = others[s0:s0 + chunk]
        mask = M_Pc[uu].toarray() > 0
        for name in out:
            sc = (U[uu] * sigmas[name]) @ Vt if name != 'pop' else np.tile(popj, (len(uu), 1))
            flat = np.where(mask, -np.inf, sc).ravel()
            m = min(L, flat.size)
            idx = np.argpartition(-flat, m - 1)[:m]
            out[name]['top'].append(np.stack([flat[idx], np.zeros(m)], axis=1))
    # negatives for R2: uniform cells never observed in M and not relocated targets
    occ = set(zip(*M.nonzero())) | {(int(a), int(b)) for a, b in R_z}
    neg = []
    while len(neg) < L:
        cand = (rng.randint(0, n_u), rng.randint(0, n_i))
        if cand not in occ:
            neg.append(cand)
    neg = np.array(neg)
    res = {}
    for name in out:
        val = (lambda rows, cols: np.einsum('ij,j,ij->i', U[rows], sigmas[name], Vt[:, cols].T)) if name != 'pop' else \
              (lambda rows, cols: popj[cols])
        hits, n = np.array(out[name]['r1_hits']), np.array(out[name]['r1_n'])
        T = np.concatenate(out[name]['top'])
        T = T[np.argsort(-T[:, 0], kind='stable')[:L]]
        d = dict(R1=float(np.mean(hits / n)), R1mic=float(hits.sum() / n.sum()), R3=float(T[:, 1].mean()),
                 R2=auc(val(R_nz[:, 0], R_nz[:, 1]), val(neg[:, 0], neg[:, 1])))
        if len(R_z):
            d['R4'] = auc(val(R_nz[:, 0], R_nz[:, 1]), val(R_z[:, 0], R_z[:, 1]))
        res[name] = d
    return res


def run_dataset(ds, relocate):
    assert ds in MAIN, f'{ds}: Phase 1 is restricted to the 20 main datasets'
    tr = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train']
    df = tr[['user_id', 'item_id']].assign(rating=1.0)
    M, _, _ = SP.convert_to_sparse_matrix(df)
    M = M.astype('float32').tocsr()
    k = min(K, int(min(M.shape) / 4))
    np.random.seed(42)
    nonzero = np.array(list(zip(M.nonzero()[0], M.nonzero()[1])))
    num = int(P * len(nonzero))
    draws = []
    for d in range(N_DRAWS):
        sel = np.random.choice(nonzero.shape[0], num, replace=False)
        R_nz = nonzero[sel]
        M_P = M.tolil()
        if relocate:
            itr = SP.sample_zero_forever(M)
            R_z = np.array([next(itr) for _ in range(num)])
            for a, b in zip(R_nz, R_z):
                M_P[b[0], b[1]] = M[a[0], a[1]]
                M_P[a[0], a[1]] = 0
        else:
            R_z = np.empty((0, 2), int)
            for a in R_nz:
                M_P[a[0], a[1]] = 0
        M_P = M_P.tocsr(); M_P.eliminate_zeros()
        (U, st, Vt), Sigma, _ = SP.compute_perturbation_impact(M, M_P, k, timing_flag=False)
        s = np.asarray(Sigma.diagonal(), float)
        pop = np.asarray(M_P.sum(axis=0)).ravel().astype(float)
        draws.append(readouts(M, M_P, R_nz, R_z, U, Vt, {'corrected': np.asarray(st, float), 'plain': s}, pop,
                              np.random.RandomState(500 + d)))
    return dict(k=k, n_removed=num, draws=draws)


def job(ds):
    path = OUT + f'{ds}.json'
    if os.path.exists(path):
        return
    t0 = time.time()
    res = dict(dataset=ds, reloc_off=run_dataset(ds, False), reloc_on=run_dataset(ds, True))
    res['seconds'] = time.time() - t0
    json.dump(res, open(path, 'w'), indent=1)
    print(ds, f"{res['seconds']:.0f}s", flush=True)


def report():
    ds = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0)
    J = {d: json.load(open(OUT + f'{d}.json')) for d in MAIN}
    rows, vals = [], {}
    cell = lambda r: f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')
    for reloc in ['reloc_off', 'reloc_on']:
        for R in ['R1', 'R1mic', 'R2', 'R3', 'R4']:
            if R == 'R4' and reloc == 'reloc_off':
                continue
            for form in ['raw', 'log ratio to popularity']:
                name = f"{R} | {reloc.replace('_', ' ')} | {form}"
                row = dict(variant=name)
                for corr in ['corrected', 'plain']:
                    per = {}
                    for d in MAIN:
                        x = np.array([dr[corr][R] for dr in J[d][reloc]['draws']])
                        p = np.array([dr['pop'][R] for dr in J[d][reloc]['draws']])
                        v = x if form == 'raw' else np.log(x / p)
                        per[d] = (v.mean(), v.std(ddof=1))
                    v = pd.Series({d: a for d, (a, b) in per.items()}, name='x')
                    X = ds[[A.PRIMARY, 'gini_item_pop', 'sparsity']].join(v)
                    tag = 'S~' if corr == 'corrected' else 'S (off)'
                    row[f'{tag}: target'] = cell(A.corr(X, 'x', A.PRIMARY)[0])
                    row[f'{tag}: partial Gini'] = cell(A.corr(X, 'x', A.PRIMARY, ['gini_item_pop'])[0])
                    row[f'{tag}: partial sparsity'] = cell(A.corr(X, 'x', A.PRIMARY, ['sparsity'])[0])
                    if corr == 'corrected':
                        sd = pd.Series({d: b for d, (a, b) in per.items()})
                        row['draw SD / between SD'] = round(sd.median() / v.std(ddof=1), 3)
                        vals[name] = v
                rows.append(row)
    T = pd.DataFrame(rows)
    print('EXPLORATORY, PHASE 1 (20 main datasets). Steps 1-4 of the paper unchanged; readouts on M~ (S~) and with the '
          'plain sigma (S, correction off); 10 draws; Spearman [95% CI] with the primary target; * = CI excludes 0.\n')
    print(T.to_markdown(index=False))
    c6 = pd.read_csv('results/exp4/phase1_values.csv', index_col=0)['C6-gain (k=50)']
    print('\nWhich variant corresponds to the stored C6-gain (log of R1mic to most-popular, relocation off, corrected):')
    for nm in [n for n in vals if 'log ratio' in n and 'reloc off' in n]:
        v = vals[nm]
        print(f'  {nm}: Spearman with stored C6-gain {pd.concat([v, c6], axis=1).corr(method="spearman").iloc[0, 1]:+.3f}, '
              f'mean |difference| {(v - c6.loc[v.index]).abs().mean():.3f}')
    T.to_csv('results/exp4/readouts_phase1.csv', index=False)
    pd.DataFrame(vals).to_csv('results/exp4/readouts_phase1_values.csv')


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        os.makedirs(OUT, exist_ok=True)
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as p:
            p.map(job, MAIN, chunksize=1)
    else:
        report()
