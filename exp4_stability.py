"""
EXPLORATORY (requested 2026-12-14), no training, 20 main datasets. Code path of the rank sweep
(exp4_ksweep2: relocation on, np.random.seed(42) per p, k = 50 SVD first in each draw and the random state
restored around other ranks, no rank cap, pooled recall of the removed interactions).
1. Stability spectrum at p = 0.1: c_j = s~_j / s_j for every direction j at k = 200 (5 draws) and for the full
   spectrum (first 2 draws, where min(n, m) <= 6000). Count of directions with c_j > 1 + p / (2 (1 - p)),
   against the best plain rank of the sweep.
2. Perturbation size p in {0.05, 0.1, 0.2, 0.3, 0.5}, k = 50 and 200, 5 draws: recall of plain, corrected,
   correction only and popularity; mean c_j and mean c_j over the top 5 directions vs 1 / (1 - p).
  nice -n 19 python exp4_stability.py run <procs>  |  report
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import exp1_study as S
import exp1_study_analysis as A
import exp4_partB as B
import exp4_ksweep as K

SP = K.SP
OUT = 'results/exp4/stability/'
MAIN = K.MAIN
PS = [0.05, 0.1, 0.2, 0.3, 0.5]


def run(ds):
    assert ds in MAIN
    tr = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train']
    M, _, _ = SP.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    M = M.astype('float32').tocsr()
    nonzero = np.array(list(zip(M.nonzero()[0], M.nonzero()[1])))
    full_ok = min(M.shape) <= 6000
    res = {'shape': list(M.shape), 'p': {}, 'c200': [], 'cfull': []}
    for p in PS:
        np.random.seed(42)
        num = int(p * len(nonzero))
        rows = []
        for d in range(5):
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
            ks = [50, 200] + (['full'] if (p == 0.1 and full_ok and d < 2) else [])
            for k in ks:
                state = np.random.get_state()
                t0 = time.time()
                U, s, st, Vt, kk = K.svd_nocap(M, M_P, k)
                if k != 50:
                    np.random.set_state(state)
                c = st / s
                o = np.argsort(-s)
                c = c[o]
                if k == 200 and p == 0.1:
                    res['c200'].append(c.tolist())
                if k == 'full':
                    res['cfull'].append(c.tolist())
                    continue
                rec = B.pooled(M_P, R_nz, U, Vt, {'plain': s, 'corrected': st, 'correction_only': st - s}, pop)
                rows.append(dict(draw=d, k=k, **rec, c_mean=float(np.mean(c)), c_top5=float(np.mean(c[:5])),
                                 seconds=time.time() - t0))
        res['p'][str(p)] = rows
    return res


def job(ds):
    pth = OUT + f'{ds}.json'
    if os.path.exists(pth):
        return
    t0 = time.time()
    r = run(ds)
    r['dataset'], r['seconds'] = ds, time.time() - t0
    json.dump(r, open(pth, 'w'))
    print(ds, f"{r['seconds']:.0f}s", flush=True)


def report():
    p = 0.1
    thr = 1 + p / (2 * (1 - p))
    J = {d: json.load(open(OUT + f'{d}.json')) for d in MAIN}
    sw = pd.read_csv('results/exp4/ksweep2_values_30.csv')
    sw = sw[sw.dataset.isin(MAIN) & (sw.score == 'plain')]
    best = sw.sort_values('recall').groupby('dataset').last().k
    # check: p = 0.1 reproduces the sweep at k = 50 and 200
    s2 = sw.set_index(['dataset', 'k']).recall
    dev = max(abs(np.mean([r['plain'] for r in J[d]['p']['0.1'] if r['k'] == k]) - s2.loc[(d, str(k))]) for d in MAIN for k in (50, 200))
    print('EXPLORATORY. Stability spectrum and perturbation size (20 main datasets, relocation on, seed 42).')
    print(f'Check: p = 0.1 plain recall at k = 50 and 200 vs the rank sweep, max |difference| = {dev:.1e}\n')
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for d in MAIN:
        C = np.array(J[d]['c200'])
        cnt = (C > thr).sum(axis=1)
        row = dict(dataset=d, n_above_k200=float(cnt.mean()), n_above_k200_sd=float(cnt.std(ddof=1)), best_plain_rank=best.get(d),
                   c1=float(C[:, 0].mean()), c_top5=float(C[:, :5].mean()))
        ax[0].plot(np.arange(1, C.shape[1] + 1), C.mean(axis=0), linewidth=1, alpha=0.7)
        if J[d]['cfull']:
            F = np.array(J[d]['cfull'])
            row['n_above_full'] = float((F > thr).sum(axis=1).mean())
            row['rank_full'] = F.shape[1]
            ax[1].plot(np.arange(1, F.shape[1] + 1), F.mean(axis=0), linewidth=1, alpha=0.7, label=d)
        rows.append(row)
    for a_, t in zip(ax, ['A. k = 200, all 20 datasets', 'B. full spectrum (10 datasets)']):
        a_.axhline(1 / (1 - p), color='#ec4647', linestyle='--', linewidth=1.2, label='1 / (1 - p)')
        a_.axhline(thr, color='#999999', linestyle=':', linewidth=1.2, label='1 + p / (2 (1 - p))')
        a_.axhline(1, color='#666666', linewidth=0.6)
        a_.set_xscale('log'); a_.set_xlabel('direction j (ordered by s_j)'); a_.set_ylabel('c_j = s~_j / s_j (mean over draws)')
        a_.set_title(t, loc='left', fontsize=10)
        for s_ in ('top', 'right'):
            a_.spines[s_].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8); ax[1].legend(frameon=False, fontsize=6, ncol=2)
    ax[1].set_yscale('log')
    fig.suptitle('Stability spectrum (exploratory), p = 0.1, relocation on', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ('png', 'pdf'):
        fig.savefig(f'results/exp4/stability_spectrum.{ext}', dpi=200)
    T = pd.DataFrame(rows).set_index('dataset')
    fu = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0)
    T = T.join(fu[[A.PRIMARY, 'mean_inter_per_user', 'sparsity']])
    print(f'1. Directions with c_j > {thr:.4f} (= 1 + p / (2 (1 - p))); 1 / (1 - p) = {1 / (1 - p):.4f}\n')
    print(T.round(3).to_markdown())
    for c in ['n_above_k200', 'n_above_full']:
        x = T[[c, 'best_plain_rank', A.PRIMARY, 'mean_inter_per_user']].dropna()
        print(f"\n{c} (n = {len(x)}): Spearman with best plain rank {spearmanr(x[c], x.best_plain_rank)[0]:+.3f}, "
              f"with the primary target {spearmanr(x[c], x[A.PRIMARY])[0]:+.3f}, with interactions per user {spearmanr(x[c], x.mean_inter_per_user)[0]:+.3f}")
    rows = []
    for d in MAIN:
        for pp, rr in J[d]['p'].items():
            for r in rr:
                rows.append(dict(dataset=d, p=float(pp), **r))
    L = pd.DataFrame(rows)
    G = L.groupby(['p', 'k', 'dataset']).mean(numeric_only=True).reset_index()
    G['b_minus_a'] = G.corrected - G.plain
    out = []
    for (pp, k), x in G.groupby(['p', 'k']):
        dd = x.b_minus_a.values
        m = dd[np.random.RandomState(0).randint(0, len(dd), size=(2000, len(dd)))].mean(axis=1)
        out.append(dict(p=pp, k=k, plain=x.plain.mean(), corrected=x.corrected.mean(), correction_only=x.correction_only.mean(),
                        popularity=x['pop'].mean(), b_minus_a=f'{dd.mean():+.5f} [{np.percentile(m, 2.5):+.5f}, {np.percentile(m, 97.5):+.5f}]',
                        b_gt_a=f'{(dd > 0).sum()}/20', c_mean=x.c_mean.mean(), c_top5=x.c_top5.mean(), c_top5_min=x.c_top5.min(),
                        c_top5_max=x.c_top5.max(), one_over_1_minus_p=1 / (1 - pp)))
    print('\n2. Perturbation size (5 draws; means over the 20 datasets)\n')
    print(pd.DataFrame(out).to_markdown(index=False, floatfmt='.4f'))
    T.to_csv('results/exp4/stability_counts.csv'); G.to_csv('results/exp4/stability_psweep.csv', index=False)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        os.makedirs(OUT, exist_ok=True)
        with Pool(int(sys.argv[2])) as p:
            p.map(job, MAIN, chunksize=1)
    else:
        report()
