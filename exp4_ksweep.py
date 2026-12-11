"""
EXPLORATORY (requested 2026-12-11): rank sweep of the readout, relocation on, 20 main datasets only (guard).
Draws: the first 5 Phase 1 relocation-on draws (np.random.seed(42); np.random.choice of int(p * nnz)
entries; each relocated with sample_zero_forever); the k = 50 SVD sits at the same point of the random
stream as in Phase 1, and the state is saved/restored around every other k, so every k uses the same
removed and relocated entries. No cap k <= min(n, m) / 4 (svds needs k < min(n, m)); full spectrum = dense
SVD of M_P where min(n, m) <= 6000.
Scores at each k: plain U S V', corrected U S~ V' (S~ = ||M v_j||), correction only U (S~ - S) V', item
popularity (column sums of M_P). Readout: pooled recall R1mic (candidates = items not in M_P).
Also mean |s~ - s| / s over the k singular values, and compute time.
  nice -n 19 python exp4_ksweep.py run <procs> <datasets...>   |   python exp4_ksweep.py report
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import exp1_rerun as E
import exp1_study as S
import exp1_study_analysis as A
import exp4_c67 as C
import exp4_partB as B

SP = E.exp1
OUT = 'results/exp4/ksweep/'
MAIN = C.DATASETS
KS = [10, 20, 50, 100, 200, 500, 1000, 'full']
N_DRAWS, P = 5, 0.1


def svd_nocap(M, M_P, k):
    if k == 'full':
        U, s, Vt = np.linalg.svd(M_P.toarray().astype(float), full_matrices=False)
        return U, s, C.corrected(M.astype(float), M_P.astype(float), s, Vt), Vt, len(s)
    (U, st, Vt), Sigma, _ = SP.compute_perturbation_impact(M, M_P, int(k), timing_flag=False)
    return U, np.asarray(Sigma.diagonal(), float), np.asarray(st, float), Vt, int(k)


def run(ds):
    assert ds in MAIN, f'{ds}: restricted to the 20 main datasets'
    tr = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train']
    M, _, _ = SP.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    M = M.astype('float32').tocsr()
    ks = [k for k in KS if (k == 'full' and min(M.shape) <= 6000) or (k != 'full' and k < min(M.shape))]
    order = [50] + [k for k in ks if k != 50]
    np.random.seed(42)
    nonzero = np.array(list(zip(M.nonzero()[0], M.nonzero()[1])))
    num = int(P * len(nonzero))
    out = {str(k): [] for k in ks}
    secs = {str(k): 0.0 for k in ks}
    for d in range(N_DRAWS):
        sel = np.random.choice(nonzero.shape[0], num, replace=False)
        R_nz = nonzero[sel]
        M_P = M.tolil()
        itr = SP.sample_zero_forever(M)
        R_z = np.array([next(itr) for _ in range(num)])
        for a, b in zip(R_nz, R_z):
            M_P[b[0], b[1]] = M[a[0], a[1]]
            M_P[a[0], a[1]] = 0
        M_P = M_P.tocsr(); M_P.eliminate_zeros()
        pop = np.asarray(M_P.sum(axis=0)).ravel().astype(float)
        for k in order:
            state = np.random.get_state()
            t0 = time.time()
            U, s, st, Vt, kk = svd_nocap(M, M_P, k)
            if k != 50:
                np.random.set_state(state)
            rec = B.pooled(M_P, R_nz, U, Vt, {'plain': s, 'corrected': st, 'correction_only': st - s}, pop)
            secs[str(k)] += time.time() - t0
            out[str(k)].append(dict(k=kk, rel_corr=float(np.mean(np.abs(st - s) / s)), **rec))
    return dict(dataset=ds, shape=list(M.shape), cap=int(min(M.shape) / 4), draws=out, seconds=secs)


def job(ds):
    p = OUT + f'{ds}.json'
    if os.path.exists(p):
        return
    r = run(ds)
    json.dump(r, open(p, 'w'), indent=1)
    print(ds, {k: round(v) for k, v in r['seconds'].items()}, flush=True)


def report():
    fu = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0)
    J = {d: json.load(open(OUT + f'{d}.json')) for d in MAIN if os.path.exists(OUT + f'{d}.json')}
    rows = []
    for d, j in J.items():
        for k, dr in j['draws'].items():
            D = pd.DataFrame(dr)
            rows.append(dict(dataset=d, k=k, k_num=(D.k.iloc[0]), cap=j['cap'], **{c: D[c].mean() for c in ['plain', 'corrected', 'correction_only', 'pop', 'rel_corr']},
                             **{f'g_{c}': np.log(D[c] / D['pop']).mean() for c in ['plain', 'corrected', 'correction_only']},
                             seconds=j['seconds'][k] / len(D)))
    L = pd.DataFrame(rows)
    cell = lambda r: f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')
    out = []
    for k in [str(k) for k in KS]:
        X = L[L.k == k].set_index('dataset')
        if X.empty:
            continue
        Xj = fu[[A.PRIMARY]].join(X, how='inner')
        diff = X.corrected - X.plain
        m = diff.values[np.random.RandomState(0).randint(0, len(diff), size=(2000, len(diff)))].mean(axis=1)
        row = dict(k=k, n=len(X), plain=X.plain.mean(), corrected=X.corrected.mean(), correction_only=X.correction_only.mean(),
                   popularity=X['pop'].mean(), b_minus_a=f"{diff.mean():+.5f} [{np.percentile(m, 2.5):+.5f}, {np.percentile(m, 97.5):+.5f}]",
                   b_gt_a=f"{(diff > 0).sum()}/{len(diff)}", mean_rel_correction=X.rel_corr.mean(),
                   sec_per_draw_median=X.seconds.median(), cap_would_apply=int((X.k_num.astype(float) > X.cap).sum()) if k != 'full' else '')
        if len(Xj) >= 4:
            for c in ['plain', 'corrected', 'correction_only']:
                row[f'rho_{c}'] = cell(A.corr(Xj, f'g_{c}', A.PRIMARY)[0])
        out.append(row)
    T = pd.DataFrame(out)
    print('EXPLORATORY. Rank sweep of the readout (pooled recall), relocation on, 5 draws, no rank cap; '
          f'{len(J)} of 20 main datasets.\n')
    print(T.to_markdown(index=False, floatfmt='.4f'))
    print('\nPer dataset: b - a (corrected minus plain raw recall) at each k\n')
    print(L.assign(d=L.corrected - L.plain).pivot(index='dataset', columns='k', values='d')[[str(k) for k in KS if str(k) in set(L.k)]].round(5).to_markdown())
    L.to_csv('results/exp4/ksweep_values.csv', index=False)
    # figure
    Tn = T.copy(); Tn['x'] = [float(k) if k != 'full' else np.nan for k in Tn.k]
    Tn = Tn.dropna(subset=['x'])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for c, col, lab in [('plain', '#666666', 'a. plain U S V\''), ('corrected', '#257de0', 'b. corrected U S~ V\''), ('correction_only', '#f47230', 'c. correction only')]:
        ax[0].plot(Tn.x, Tn[c], marker='o', color=col, linewidth=2, label=lab)
    ax[0].axhline(T.popularity.iloc[0], color='#008a17', linewidth=1.5, linestyle='--', label='d. item popularity')
    ax[0].set_xscale('log'); ax[0].set_xlabel('k'); ax[0].set_ylabel('mean pooled recall (raw)'); ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title(f'A. Recall of the removed interactions ({len(J)} datasets)', loc='left', fontsize=10)
    if 'rho_plain' in Tn:
        for c, col in [('plain', '#666666'), ('corrected', '#257de0'), ('correction_only', '#f47230')]:
            ax[1].plot(Tn.x, [float(v.split()[0]) for v in Tn[f'rho_{c}']], marker='o', color=col, linewidth=2, label=c)
        ax[1].set_xscale('log'); ax[1].set_xlabel('k'); ax[1].set_ylabel('Spearman with the primary target'); ax[1].axhline(0, color='#999999', lw=0.8)
        ax[1].set_title('B. log ratio to popularity vs target', loc='left', fontsize=10); ax[1].legend(frameon=False, fontsize=8)
    for a_ in ax:
        a_.grid(True, color='#e5e5e5', linewidth=0.6)
        for s_ in ('top', 'right'):
            a_.spines[s_].set_visible(False)
    fig.suptitle('Rank sweep (exploratory), relocation on, 20 main datasets', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ('png', 'pdf'):
        fig.savefig(f'results/exp4/ksweep_figure.{ext}', dpi=200)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        os.makedirs(OUT, exist_ok=True)
        with Pool(int(sys.argv[2])) as p:
            p.map(job, sys.argv[3:] or MAIN, chunksize=1)
    else:
        report()
