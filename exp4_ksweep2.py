"""
EXPLORATORY (2026-12-11): rank sweep, second part. 20 main datasets only (guard). Relocation on; the Phase 1
draws (np.random.seed(42), int(p * nnz) entries relocated with sample_zero_forever; the k = 50 SVD at the same
point of the random stream as in Phase 1; the random state restored around every other rank), so every rank
sees the same removed and relocated entries. No rank cap.
Remaining 17 datasets: k in {10, 50, 200}, 5 draws (plain, corrected, correction only); full spectrum where
min(n, m) <= 6000, first 2 draws. All 20 datasets: plain-only controls k in {1, 2, 3, 5} (5 draws) and a
flat-spectrum score U V' at k = 50 and 200 (5 draws). The three pilot datasets keep their k = 10..1000/full
results from exp4_ksweep.py (results/exp4/ksweep/).
  nice -n 19 python exp4_ksweep2.py run <procs>   |   python exp4_ksweep2.py report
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

import exp1_study as S
import exp1_study_analysis as A
import exp4_partB as B
import exp4_ksweep as K

SP = K.SP
OUT = 'results/exp4/ksweep2/'
MAIN = K.MAIN
PILOT = ['RentTheRunway', 'lastfm', 'steam']


def spec(ds, shape):
    s = {1: (5, ['plain']), 2: (5, ['plain']), 3: (5, ['plain']), 5: (5, ['plain'])}
    if ds in PILOT:
        s.update({50: (5, ['flat']), 200: (5, ['flat'])})
    else:
        s.update({10: (5, ['plain', 'corrected', 'correction_only']), 50: (5, ['plain', 'corrected', 'correction_only', 'flat']),
                  200: (5, ['plain', 'corrected', 'correction_only', 'flat'])})
        if min(shape) <= 6000:
            s['full'] = (2, ['plain', 'corrected', 'correction_only'])
    return s


def run(ds):
    assert ds in MAIN, f'{ds}: restricted to the 20 main datasets'
    tr = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train']
    M, _, _ = SP.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    M = M.astype('float32').tocsr()
    sp = spec(ds, M.shape)
    order = [50] + [k for k in sp if k != 50]
    np.random.seed(42)
    nonzero = np.array(list(zip(M.nonzero()[0], M.nonzero()[1])))
    num = int(K.P * len(nonzero))
    out = {str(k): [] for k in sp}
    secs = {str(k): 0.0 for k in sp}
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
        for k in order:
            n_draws, scores = sp[k]
            state = np.random.get_state()
            if d >= n_draws:
                continue
            t0 = time.time()
            U, s, st, Vt, kk = K.svd_nocap(M, M_P, k)
            if k != 50:
                np.random.set_state(state)
            sig = {'plain': s, 'corrected': st, 'correction_only': st - s, 'flat': np.ones_like(s)}
            rec = B.pooled(M_P, R_nz, U, Vt, {n: sig[n] for n in scores}, pop)
            secs[str(k)] += time.time() - t0
            row = dict(k=kk, **rec)
            if 'corrected' in scores:
                rel = np.abs(st - s) / s
                row.update(rel_corr_mean=float(np.mean(rel[np.isfinite(rel)])), rel_corr_median=float(np.median(rel)))
            out[str(k)].append(row)
    return dict(dataset=ds, shape=list(M.shape), cap=int(min(M.shape) / 4), draws=out, seconds=secs)


def job(ds):
    p = OUT + f'{ds}.json'
    if os.path.exists(p):
        return
    r = run(ds)
    json.dump(r, open(p, 'w'), indent=1)
    print(ds, {k: round(v) for k, v in r['seconds'].items()}, flush=True)


def long():
    rows = []
    for d in MAIN:
        for src in ['results/exp4/ksweep/', OUT]:
            p = src + f'{d}.json'
            if not os.path.exists(p):
                continue
            j = json.load(open(p))
            for k, dr in j['draws'].items():
                for i, x in enumerate(dr):
                    for score in ['plain', 'corrected', 'correction_only', 'flat']:
                        if score in x:
                            rows.append(dict(dataset=d, k=k, draw=i, score=score, recall=x[score], pop=x['pop'],
                                             rel_corr_median=x.get('rel_corr_median', np.nan), rel_corr_mean=x.get('rel_corr', x.get('rel_corr_mean', np.nan)),
                                             seconds=j['seconds'][k] / len(dr), cap=j['cap'], k_num=x['k']))
    L = pd.DataFrame(rows)
    L = L.drop_duplicates(['dataset', 'k', 'draw', 'score'], keep='last')
    return L


def report():
    L = long()
    L['gain'] = np.log(L.recall / L['pop'])
    fu = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0)
    cell = lambda r: f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')
    KS = ['1', '2', '3', '5', '10', '50', '200', 'full']
    G = L.groupby(['dataset', 'k', 'score']).agg(recall=('recall', 'mean'), pop=('pop', 'mean'), gain=('gain', 'mean'),
                                                  rel_med=('rel_corr_median', 'mean'), rel_mean=('rel_corr_mean', 'mean'),
                                                  sec=('seconds', 'first')).reset_index()
    print('EXPLORATORY. Rank sweep, relocation on, 20 main datasets (pilot datasets also have k = 20, 100, 500, 1000).\n')
    rows = []
    for k in KS:
        x = G[G.k == k]
        if x.empty:
            continue
        w = x.pivot(index='dataset', columns='score', values='recall')
        row = dict(k=k, n=len(w), **{f'recall_{c}': w[c].mean() for c in ['plain', 'corrected', 'correction_only', 'flat'] if c in w},
                   recall_pop=x.groupby('dataset')['pop'].first().mean())
        if 'corrected' in w:
            dd = (w.corrected - w.plain).dropna()
            m = dd.values[np.random.RandomState(0).randint(0, len(dd), size=(2000, len(dd)))].mean(axis=1)
            row.update(b_minus_a=f"{dd.mean():+.5f} [{np.percentile(m, 2.5):+.5f}, {np.percentile(m, 97.5):+.5f}]", b_gt_a=f'{(dd > 0).sum()}/{len(dd)}',
                       rel_corr_mean=x[x.score == 'corrected'].rel_mean.mean(), rel_corr_median=x[x.score == 'corrected'].rel_med.mean())
        row['sec_per_draw_median'] = x.groupby('dataset').sec.first().median()
        rows.append(row)
    print('1-5. Recall (raw, mean over datasets), corrected - plain, size of the correction, time\n')
    print(pd.DataFrame(rows).to_markdown(index=False, floatfmt='.4f'))
    rows = []
    for k in KS:
        for sc in ['plain', 'corrected', 'correction_only', 'flat']:
            x = G[(G.k == k) & (G.score == sc)].set_index('dataset')
            if len(x) < 4:
                continue
            X = fu[[A.PRIMARY, 'gini_item_pop', 'sparsity']].join(x.gain.rename('g'), how='inner')
            rows.append(dict(k=k, score=sc, n=len(X), target=cell(A.corr(X, 'g', A.PRIMARY)[0]),
                             partial_gini=cell(A.corr(X, 'g', A.PRIMARY, ['gini_item_pop'])[0]),
                             partial_sparsity=cell(A.corr(X, 'g', A.PRIMARY, ['sparsity'])[0])))
    print('\nSpearman of log(recall / popularity recall) with the primary target\n')
    print(pd.DataFrame(rows).to_markdown(index=False))
    pl = G[G.score == 'plain'].sort_values('recall').groupby('dataset').last()
    co = G[(G.score == 'correction_only') & (G.k == '50')].set_index('dataset')
    T = pd.DataFrame({'best_plain_recall': pl.recall, 'best_plain_k': pl.k, 'correction_only_k50': co.recall,
                      'popularity': co['pop']})
    T['correction_only_higher'] = T.correction_only_k50 > T.best_plain_recall
    print(f'\nPer dataset: best plain recall over all k tested vs correction-only at k = 50 '
          f'(correction only higher on {int(T.correction_only_higher.sum())} of {len(T)})\n')
    print(T.round(4).to_markdown())
    v = pd.read_csv('results/exp4/readouts_phase1_values.csv', index_col=0)['R1mic | reloc on | log ratio to popularity']
    X = pd.DataFrame({'co_gain_k50': co.gain, 'phase1_variant': v}).dropna()
    r = A.corr(X, 'co_gain_k50', 'phase1_variant')[0]
    print(f"\nRank agreement across datasets, correction-only gain (k = 50) vs the Phase 1 variant: {cell(r)} (n = {r['n']})")
    w = G[G.score.isin(['plain', 'corrected'])].pivot_table(index=['dataset'], columns=['k', 'score'], values='recall')
    bm = pd.DataFrame({k: w[(k, 'corrected')] - w[(k, 'plain')] for k in KS if (k, 'corrected') in w})
    print('\nPer dataset: corrected - plain raw recall at each k\n')
    print(bm.round(5).to_markdown())
    G.to_csv('results/exp4/ksweep2_values.csv', index=False)
    # figure
    agg = G.groupby(['k', 'score']).recall.mean().unstack()
    agg = agg.loc[[k for k in KS if k in agg.index and k != 'full']]
    xs = agg.index.astype(float)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for c, col, lab in [('plain', '#666666', "a. plain U S V'"), ('corrected', '#257de0', "b. corrected U S~ V'"),
                        ('correction_only', '#f47230', 'c. correction only'), ('flat', '#6a4ce2', "flat U V'")]:
        if c in agg:
            ok = agg[c].notna()
            ax[0].plot(xs[ok], agg[c][ok], marker='o', color=col, linewidth=2, label=lab)
    ax[0].axhline(G.groupby('dataset')['pop'].first().mean(), color='#008a17', linestyle='--', linewidth=1.5, label='d. item popularity')
    ax[0].set_xscale('log'); ax[0].set_xlabel('k'); ax[0].set_ylabel('mean pooled recall (raw)')
    ax[0].set_title('A. Recall of the removed interactions, 20 datasets', loc='left', fontsize=10); ax[0].legend(frameon=False, fontsize=8)
    R = pd.DataFrame(rows)
    for c, col in [('plain', '#666666'), ('corrected', '#257de0'), ('correction_only', '#f47230'), ('flat', '#6a4ce2')]:
        x = R[(R.score == c) & (R.k != 'full')]
        if len(x):
            ax[1].plot(x.k.astype(float), [float(t.split()[0]) for t in x.target], marker='o', color=col, linewidth=2, label=c)
    ax[1].axhline(0, color='#999999', linewidth=0.8)
    ax[1].set_xscale('log'); ax[1].set_xlabel('k'); ax[1].set_ylabel('Spearman with the primary target')
    ax[1].set_title('B. log(recall / popularity) vs target', loc='left', fontsize=10); ax[1].legend(frameon=False, fontsize=8)
    for a_ in ax:
        a_.grid(True, color='#e5e5e5', linewidth=0.6)
        for s_ in ('top', 'right'):
            a_.spines[s_].set_visible(False)
    fig.suptitle('Rank sweep (exploratory), relocation on, 20 main datasets', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ('png', 'pdf'):
        fig.savefig(f'results/exp4/ksweep2_figure.{ext}', dpi=200)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        os.makedirs(OUT, exist_ok=True)
        with Pool(int(sys.argv[2])) as p:
            p.map(job, PILOT + [d for d in MAIN if d not in PILOT], chunksize=1)
    else:
        report()
