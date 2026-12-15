"""
EXPLORATORY (requested 2026-12-15), no training. Rank-based interaction scores from the held-out rebuild used for
SC (exp2_scores.sc_and_svd_heldout: 10 partitions, 3 repetitions with np.random.seed(0, 1, 2), relocation of the
partition, k = 50 capped, compute_perturbation_impact). For every interaction (u, i), in the partition where it is
held out: percentile rank of i among u's candidate items (items not in u's row of M_P), ties one half, r = 1 = top:
  r_corr (U S~ V'), r_plain (U S V'), r_pop (column sums of M_P); mean over the 3 repetitions.
  S_rank = r_svd ; S_rel = r_svd - r_pop. Noise scores for AUC: 1 - S_rank and -S_rel (higher = noise).
Also SC (squared error, as stored) to check the reproduction.
Conditions: clean and the four stored injected conditions (pop_r20, pop_r10, pop_r30, uni_r20). 20 main datasets.
  nice -n 19 python exp6_rankscore.py run <procs> | time <ds> | report
"""
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import exp2_scores as X2
from structural_perturbation import compute_perturbation_impact, convert_to_sparse_matrix, sample_zero_forever

OUT = 'results/exp6/rank/'
DS = X2.DATASETS
CONDS = ['clean', 'pop_r20', 'pop_r10', 'pop_r30', 'uni_r20']


def frame(ds, cond):
    if cond == 'clean':
        tr, va, te, items = X2.load(ds)
        return tr[[c for c in X2.SCORE_COLS if c in tr.columns]].copy(), None
    noisy = pd.read_pickle(X2.OUT + f'injected/{ds}__{cond}.pkl')
    lab = noisy.pop('injected').to_numpy()
    return noisy[[c for c in X2.SCORE_COLS if c in noisy.columns]].copy(), lab


def pct(S, rows, cols, n_cand):
    v = S[rows, cols]
    block = S[rows]
    less = (block < v[:, None]).sum(1)
    eq = (block == v[:, None]).sum(1) - 1                     # exclude the item itself
    return (less + 0.5 * eq) / np.maximum(n_cand - 1, 1)


def ranks(df):
    df = df.assign(rating=1.0)
    M, umap, imap = convert_to_sparse_matrix(df)
    M = M.astype('float32')
    k = min(X2.K_MAX, int(min(M.shape) / 4))
    rows, cols = umap[df.user_id].to_numpy(), imap[df.item_id].to_numpy()
    n = len(df)
    out = {s: np.zeros(n) for s in ['corr', 'plain', 'pop', 'sc']}
    for rep in X2.P_REPS:
        np.random.seed(rep)
        parts = np.array_split(np.random.permutation(n), X2.N_PARTITIONS)
        for part in parts:
            M_P = M.tolil()
            zero_cells = sample_zero_forever(M)
            for j in part:
                nr, nc = next(zero_cells)
                M_P[nr, nc] = M[rows[j], cols[j]]
                M_P[rows[j], cols[j]] = 0
            M_P = M_P.tocsr(); M_P.eliminate_zeros()
            (U, s_t, Vt), Sigma, _ = compute_perturbation_impact(M, M_P, k)
            s = Sigma.diagonal()
            pr, pc = rows[part], cols[part]
            out['sc'][part] += (1.0 - np.einsum('ij,j,ij->i', U[pr], s_t, Vt[:, pc].T)) ** 2
            pop = np.asarray(M_P.sum(axis=0)).ravel().astype(float)
            order = np.argsort(pr, kind='stable')
            ur = np.unique(pr)
            for c0 in range(0, len(ur), 800):
                uu = ur[c0:c0 + 800]
                loc = {u: t for t, u in enumerate(uu)}
                sel = order[np.isin(pr[order], uu)]
                lr = np.array([loc[u] for u in pr[sel]])
                obs = M_P[uu].toarray() > 0
                n_cand = (~obs).sum(1)[lr]
                for name, sig in [('corr', s_t), ('plain', s), ('pop', None)]:
                    S = (U[uu] * sig) @ Vt if sig is not None else np.tile(pop, (len(uu), 1))
                    S = np.where(obs, np.inf, S)                       # observed items never rank below
                    out[name][part[sel]] += pct(S, lr, pc[sel], n_cand)
    return {k_: v / len(X2.P_REPS) for k_, v in out.items()}


def job(args):
    ds, cond = args
    p = OUT + f'{ds}__{cond}.pkl'
    if os.path.exists(p):
        return
    t0 = time.time()
    df, lab = frame(ds, cond)
    r = ranks(df)
    pickle.dump(dict(ranks=r, label=lab, seconds=time.time() - t0), open(p, 'wb'))
    print(ds, cond, f'{time.time() - t0:.0f}s', flush=True)


def report():
    from scipy.stats import ttest_1samp
    rows, dev = [], 0.0
    for ds in DS:
        for cond in CONDS[1:]:
            R = pickle.load(open(OUT + f'{ds}__{cond}.pkl', 'rb'))
            st = pickle.load(open(X2.OUT + f'scores/{ds}__{cond}.pkl', 'rb'))['scores']
            dev = max(dev, np.abs(R['ranks']['sc'] - st.SC.values).max())
            y, r = R['label'], R['ranks']
            sc = {'S_rank (corrected)': 1 - r['corr'], 'S_rank (plain)': 1 - r['plain'], 'S_rel (corrected)': -(r['corr'] - r['pop']),
                  'S_rel (plain)': -(r['plain'] - r['pop']), 'r_pop only': 1 - r['pop']}
            sc.update({s: st[s].values for s in ['SC', 'SVD_heldout', 'CE_loss', 'Sim', 'popularity']})
            for name, v in sc.items():
                rows.append(dict(dataset=ds, condition=cond, score=name, auc=roc_auc_score(y, v)))
    T = pd.DataFrame(rows)
    print(f'EXPLORATORY. Rank-based scores from the SC rebuild; SC recomputed vs stored max |diff| {dev:.1e}\n')
    for cond in CONDS[1:]:
        w = T[T.condition == cond].pivot(index='dataset', columns='score', values='auc')
        out = []
        for s in w.columns:
            d = w[s] - w['SC']
            b = d.values[np.random.RandomState(0).randint(0, len(d), size=(2000, len(d)))].mean(axis=1)
            out.append(dict(score=s, mean_auc=w[s].mean(), minus_SC=d.mean(), ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5),
                            better_than_SC=int((d > 0).sum())))
        print(f'\n## {cond}\n')
        print(pd.DataFrame(out).sort_values('mean_auc', ascending=False).to_markdown(index=False, floatfmt='.4f'))
    T.to_csv('results/exp6/rank_auc.csv', index=False)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == 'time':
        job((sys.argv[2], 'pop_r20'))
    elif sys.argv[1] == 'run':
        with Pool(int(sys.argv[2])) as p:
            p.map(job, [(d, c) for c in CONDS for d in DS], chunksize=1)
    else:
        report()
