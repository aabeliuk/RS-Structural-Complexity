"""
EXPLORATORY (requested 2026-12-21), no training. Spectral correction factors and recovery across ranks.
30 datasets, seed-0 400k training matrix, binary, p = 0.1, 5 perturbations, relocation on: the 5 draws of H of the main
SC_rank values (np.random.seed(42), exp5.metric_df sequence; the in-stream k = 50 SVD keeps the random stream identical).
Ranks k in {10, 20, 50, 100, 200, 500, 1000, 2000}, capped at min(n, m) - 1; 'full' = min(n, m) where a dense SVD of M_P
fits (min(n, m) <= 6000, as in the earlier rank sweeps).
Decompositions per draw:
  k = 50: the in-stream svds of the library (compute_perturbation_impact), i.e. the paper's SC_rank;
  other k: leading k triplets of one reference decomposition of M_P: dense SVD (min(n, m) <= 6000) or the top
  K_ref = min(2000, min(n, m) - 1) triplets otherwise (method: REF_METHOD). Check: the reference truncated at k = 50
  vs the in-stream k = 50 (recall and SC_rank).
Per direction: sigma_i (M_P), sigma~_i = ||M v_i|| (library correction), c_i = sigma~_i / sigma_i.
  c_bar = sum(c_i s_i^2) / sum(s_i^2) = sum(s~_i s_i) / sum(s_i^2)
  delta_k = sqrt(sum((c_i - c_bar)^2 s_i^2) / (c_bar^2 sum s_i^2)) = sqrt(sum((s~_i - c_bar s_i)^2) / (c_bar^2 sum s_i^2))
  (second form used: finite when some s_i = 0 at full rank).
Readout (exp4_partB.pooled, same mask, ties and jitter): Rec(M~) with U S~ V', Rec(M^) with U S V', Rec(pop);
SC_rank = log(Rec / Rec(pop)) for both; overlap = mean over users with H_a of |Top_a(M~) & Top_a(M^)| / |H_a|.
Values per draw -> results/exp4/csweep/<ds>.json; c_i, s_i, s~_i per draw and k -> <ds>_c.npz.
  OMP_NUM_THREADS=4 nice -n 19 python exp_csweep.py run <procs> [ds...] | report
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.linalg as sl
from scipy.sparse.linalg import svds

import exp1_study_analysis as A
import exp5

SP = exp5.SP
OUT = 'results/exp4/csweep/'
MAIN, ADDED = exp5.MAIN, exp5.ADDED
KS = [10, 20, 50, 100, 200, 500, 1000, 2000]
DENSE_MAX = 6000
REF_METHOD = os.environ.get('CSWEEP_REF', 'arpack')   # Gram + eigh benchmarked slower (Behance > 15 min vs 723 s)


def reference(M_P, kref):
    """Leading singular triplets of M_P (descending): U (n x r), s (r), Vt (r x m)."""
    n, m = M_P.shape
    if min(n, m) <= DENSE_MAX:
        U, s, Vt = np.linalg.svd(M_P.toarray().astype(float), full_matrices=False)
        return U, s, Vt
    if REF_METHOD == 'gram':                                   # eigh of the Gram matrix of the smaller side, float64
        A_ = M_P.astype(float) if m <= n else M_P.T.tocsr().astype(float)
        G = (A_.T @ A_).toarray()
        w, V = sl.eigh(G, subset_by_index=[G.shape[0] - kref, G.shape[0] - 1], driver='evr')
        del G
        o = np.argsort(w)[::-1]
        s, V = np.sqrt(np.maximum(w[o], 0)), V[:, o]
        W = (A_ @ V) / s                                     # other side
        return (W, s, V.T) if m <= n else (V, s, W.T)
    U, s, Vt = svds(M_P.astype(float), k=kref, solver=REF_METHOD)
    o = np.argsort(s)[::-1]
    return U[:, o], s[o], Vt[o]


def readout(M_P, R_nz, U, Vt, s, st, pop, chunk=1000):
    """exp4_partB.pooled for corrected, plain and popularity, plus the per-user top-set overlap."""
    rem = {}
    for r, c in R_nz:
        rem.setdefault(int(r), []).append(int(c))
    users = np.array(sorted(rem))
    jit = pop + np.random.RandomState(0).rand(len(pop)) * 1e-6
    hits = dict(corrected=0, plain=0, pop=0)
    ov = []
    for s0 in range(0, len(users), chunk):
        uu = users[s0:s0 + chunk]
        mask = M_P[uu].toarray() > 0
        sc = {'corrected': np.where(mask, -np.inf, (U[uu] * st) @ Vt), 'plain': np.where(mask, -np.inf, (U[uu] * s) @ Vt),
              'pop': np.where(mask, -np.inf, np.tile(jit, (len(uu), 1)))}
        for j, u in enumerate(uu):
            items = rem[u]
            n = len(items)
            top = {}
            for name in hits:
                top[name] = np.argpartition(-sc[name][j], n - 1)[:n]
                hits[name] += np.isin(items, top[name]).sum()
            ov.append(len(np.intersect1d(top['corrected'], top['plain'])) / n)
    out = {f'rec_{n}': h / len(R_nz) for n, h in hits.items()}
    out['overlap'] = float(np.mean(ov))
    return out


def spectral(s, st):
    s, st = np.asarray(s, float), np.asarray(st, float)
    cbar = (st * s).sum() / (s ** 2).sum()
    delta = np.sqrt(((st - cbar * s) ** 2).sum() / (cbar ** 2 * (s ** 2).sum()))
    with np.errstate(divide='ignore', invalid='ignore'):
        c = st / s
    ok = s > 1e-10 * s.max()
    return c, dict(c_bar=float(cbar), delta=float(delta), c_mean=float(np.mean(c[ok])), c_median=float(np.median(c[ok])),
                   c_min=float(np.min(c[ok])), c_max=float(np.max(c[ok])), n_zero_sigma=int((~ok).sum()))


def run(ds):
    tr = pickle.load(open(f'results/exp1_study/splits/{ds}__b400k_s0.pkl', 'rb'))['train']
    M, _, _ = SP.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    M = M.astype('float32').tocsr()
    mn = min(M.shape)
    kref = mn if mn <= DENSE_MAX else min(2000, mn - 1)
    ks = sorted({min(k, mn - 1) for k in KS}) + (['full'] if mn <= DENSE_MAX else [])
    Md = M.astype(float)
    np.random.seed(42)
    nonzero = np.array(list(zip(M.nonzero()[0], M.nonzero()[1])))
    num = int(0.1 * len(nonzero))
    rows, cvec, secs = [], {}, {}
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
        t0 = time.time()
        (U5, st5, Vt5), Sig5, _ = SP.compute_perturbation_impact(M, M_P, min(50, int(mn / 4)), timing_flag=False)
        state = np.random.get_state()
        pop = np.asarray(M_P.sum(axis=0)).ravel().astype(float)
        s5 = np.asarray(Sig5.diagonal(), float)
        r = readout(M_P, R_nz, U5, Vt5, s5, np.asarray(st5, float), pop)
        c, sp_ = spectral(s5, st5)
        rows.append(dict(draw=d, k='50', k_eff=len(s5), source='instream', **sp_, **r))
        cvec[f'd{d}_k50_instream'] = np.stack([s5, np.asarray(st5, float), c])
        secs['instream50'] = secs.get('instream50', 0) + time.time() - t0
        t0 = time.time()
        U, s, Vt = reference(M_P, kref)
        secs['reference'] = secs.get('reference', 0) + time.time() - t0
        MV = Md @ Vt.T                                         # sigma~_j = ||M v_j|| (library definition, all j at once)
        stall = np.sqrt((MV ** 2).sum(axis=0))
        del MV
        for k in ks:
            t0 = time.time()
            kk = mn if k == 'full' else k
            r = readout(M_P, R_nz, U[:, :kk], Vt[:kk], s[:kk], stall[:kk], pop)
            c, sp_ = spectral(s[:kk], stall[:kk])
            rows.append(dict(draw=d, k=str(k) if k == 'full' or k in KS else f'{[x for x in KS if min(x, mn - 1) == k][0]}',
                             k_eff=kk, source='reference', **sp_, **r))
            cvec[f'd{d}_k{kk}_ref'] = np.stack([s[:kk], stall[:kk], c])
            secs[str(k)] = secs.get(str(k), 0) + time.time() - t0
        np.random.set_state(state)
        print(ds, 'draw', d, {k: round(v) for k, v in secs.items()}, flush=True)
    return dict(dataset=ds, shape=list(M.shape), kref=kref, ref_method='dense' if mn <= DENSE_MAX else REF_METHOD,
                rows=rows, seconds=secs), cvec


def job(ds):
    p = OUT + f'{ds}.json'
    if os.path.exists(p):
        return
    t0 = time.time()
    res, cvec = run(ds)
    res['total_seconds'] = time.time() - t0
    np.savez_compressed(OUT + f'{ds}_c.npz', **cvec)
    json.dump(res, open(p, 'w'), indent=1)
    print(ds, 'done', f'{time.time() - t0:.0f}s', flush=True)


def table():
    rows = []
    for ds in MAIN + ADDED:
        j = json.load(open(OUT + f'{ds}.json'))
        D = pd.DataFrame(j['rows'])
        D['sc_corr'] = np.log(D.rec_corrected / D.rec_pop)
        D['sc_plain'] = np.log(D.rec_plain / D.rec_pop)
        for (k, src), x in D.groupby(['k', 'source']):
            rows.append(dict(dataset=ds, group='main' if ds in MAIN else 'added', k=k, source=src, k_eff=int(x.k_eff.iloc[0]),
                             c_bar=x.c_bar.mean(), delta=x.delta.mean(), c_min=x.c_min.mean(), c_median=x.c_median.mean(),
                             c_max=x.c_max.mean(), rec_tilde=x.rec_corrected.mean(), rec_hat=x.rec_plain.mean(),
                             rec_pop=x.rec_pop.mean(), ratio=x.rec_corrected.mean() / x.rec_plain.mean(),
                             SC_rank_tilde=x.sc_corr.mean(), SC_rank_hat=x.sc_plain.mean(), overlap=x.overlap.mean()))
    return pd.DataFrame(rows)


def report():
    T = table()
    ref50 = T[(T.k == '50') & (T.source == 'reference')].set_index('dataset')
    ins50 = T[(T.k == '50') & (T.source == 'instream')].set_index('dataset')
    stored = pd.Series({d: exp5.stored_metric(d) for d in MAIN + ADDED})
    P = pd.concat([T[T.k != '50'], ins50.reset_index()], ignore_index=True)       # k = 50 = the paper's SC_rank (in-stream)
    order = [str(k) for k in KS] + ['full']
    P['k'] = pd.Categorical(P.k, order, ordered=True)
    P = P.sort_values(['group', 'dataset', 'k'], ascending=[False, True, True])
    fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
    cell = lambda r: f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')
    print('EXPLORATORY. Correction factors and recovery across ranks: 30 datasets, p = 0.1, 5 perturbations (the SC_rank '
          'draws of H), relocation on; k capped at min(n, m) - 1; full rank where min(n, m) <= 6000.\n')
    print(f"Checks. In-stream k = 50 SC_rank vs stored: max |diff| {(ins50.SC_rank_tilde - stored).abs().max():.1e}. "
          f"Reference decomposition truncated at k = 50 vs in-stream: max |diff| SC_rank(M~) "
          f"{(ref50.SC_rank_tilde - ins50.SC_rank_tilde).abs().max():.1e}, SC_rank(M^) {(ref50.SC_rank_hat - ins50.SC_rank_hat).abs().max():.1e}, "
          f"delta {(ref50.delta - ins50.delta).abs().max():.1e}, c_bar {(ref50.c_bar - ins50.c_bar).abs().max():.1e}.\n")
    cols = ['k_eff', 'c_bar', 'delta', 'c_min', 'c_median', 'c_max', 'rec_tilde', 'rec_hat', 'ratio', 'SC_rank_tilde', 'SC_rank_hat', 'overlap']
    fin = lambda v: v[np.isfinite(v)].mean()
    M_ = P.groupby('k', observed=True).agg(n=('dataset', 'count'), **{c: (c, fin) for c in cols[1:]})
    bad = P[~np.isfinite(P.SC_rank_tilde) | ~np.isfinite(P.SC_rank_hat)]
    print('Non-finite SC_rank (a draw with zero recovered interactions, log 0): ' + (', '.join(f'{d} k = {k}' for d, k in bad[['dataset', 'k']].values) or 'none')
          + '; excluded from the means below, ranked lowest in the Spearman correlations.\n')
    print('Means by k over the datasets that have that k (k = 2000 is k = 1858 on lastfm; full: datasets with min(n, m) <= 6000)\n')
    print(M_.to_markdown(floatfmt='.4f'))
    # pooled (dataset, k) Spearman, cluster bootstrap over datasets
    from scipy.stats import spearmanr
    print('\nSpearman between delta_k and the recovery ratio Rec(M~)/Rec(M^) across (dataset, k) pairs '
          '[95% CI: bootstrap over datasets, all of a dataset\'s k kept together, 2,000, seed 0]\n')
    rows = []
    for lab, sub in [('finite k (8 ranks)', P[P.k != 'full']), ('finite k + full', P)]:
        for sl, ds in [('30', MAIN + ADDED), ('20 main', MAIN), ('10 added', ADDED)]:
            x = sub[sub.dataset.isin(ds)]
            rho = spearmanr(x.delta, x.ratio)[0]
            g = {d: v for d, v in x.groupby('dataset')}
            rs = np.random.RandomState(0)
            bs = []
            for _ in range(2000):
                b = pd.concat([g[d] for d in rs.choice(list(g), len(g))])
                bs.append(spearmanr(b.delta, b.ratio)[0])
            w = x.groupby('dataset').apply(lambda y: spearmanr(y.delta, y.ratio)[0]).dropna()
            rows.append({'pairs': lab, 'datasets': sl, 'n pairs': len(x), 'pooled rho': f'{rho:+.3f} [{np.nanpercentile(bs, 2.5):+.3f}, {np.nanpercentile(bs, 97.5):+.3f}]',
                         'mean within-dataset rho': f'{w.mean():+.3f} ({(w > 0).sum()}/{len(w)} positive)'})
    print(pd.DataFrame(rows).to_markdown(index=False))
    print('\nSpearman with the gain (log best / most-popular NDCG@10) at each k, both reconstructions '
          '[bootstrap 95% CI, 2,000, seed 0] (* = CI excludes 0)\n')
    rows = []
    for k in order:
        x = P[P.k == k].set_index('dataset')
        if len(x) < 4:
            continue
        Y = fu[[A.PRIMARY]].join(x[['SC_rank_tilde', 'SC_rank_hat', 'ratio', 'delta']], how='inner')
        r = {'k': k, 'n': len(Y)}
        for c, lab in [('SC_rank_tilde', 'SC_rank(M~)'), ('SC_rank_hat', 'SC_rank(M^)')]:
            for sl, ds in [('30', MAIN + ADDED), ('20', MAIN), ('10', ADDED)]:
                yy = Y[Y.index.isin(ds)]
                r[f'{lab}: {sl}'] = cell(A.corr(yy, c, A.PRIMARY)[0]) if len(yy) >= 4 else ''
        r['delta: 30'] = cell(A.corr(Y, 'delta', A.PRIMARY)[0])
        rows.append(r)
    print(pd.DataFrame(rows).to_markdown(index=False))
    print('\nPer dataset and k (mean over the 5 draws; ratio = Rec(M~)/Rec(M^); k = 50 = in-stream):\n')
    print(P[['dataset', 'k'] + cols].round(4).to_markdown(index=False))
    P.drop(columns='source').to_csv('results/exp4/csweep_values.csv', index=False)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == 'run':
        names = sys.argv[3:] or sorted(MAIN + ADDED, key=lambda d: d)
        with Pool(int(sys.argv[2])) as p:
            p.map(job, names, chunksize=1)
    else:
        report()
