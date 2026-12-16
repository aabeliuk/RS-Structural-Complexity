"""
Experiment 6 extension (EXP6_DESIGN.md, 556e988), Step 2 scores on the 10 added datasets.
Noise injection: exp2_scores.inject (unchanged, seed 0). Scores: one held-out rebuild per condition gives SC,
SVD-heldout and the rank scores (exp2_scores.sc_and_svd_heldout + exp6_rankscore.ranks, same procedure), with every
draw of ours from np.random.default_rng(rep); relocation uniform over empty cells without replacement (law of
sample_zero_forever); the global state is reset before each library SVD (start vector only). Other scores:
selection_baselines as in exp2_scores.all_scores.
  nice -n 19 python exp6x_scores.py run <procs> | check
Output: results/exp6/ext30/scores/<ds>__<cond>.pkl, results/exp6/ext30/injected/<ds>__<cond>.pkl
"""
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import exp2_scores as X2
import selection_baselines as SB
from structural_perturbation import compute_perturbation_impact, convert_to_sparse_matrix

OUT = 'results/exp6/ext30/'
ADDED = ['gowalla', 'foursquare_TKY', 'tmall-buy', 'retailrocket-view', 'ta-feng', 'mind', 'Amazon_Electronics',
         'KGRec-music', 'Amazon_Clothing_Shoes_and_Jewelry', 'Alibaba-iFashion']
CONDS = [('pop_r20', 0.2, 'pop'), ('clean', 0.0, None), ('pop_r10', 0.1, 'pop'), ('pop_r30', 0.3, 'pop'), ('uni_r20', 0.2, 'uniform')]
SVD_STATE = 20261216


def zero_cells(M, rng):
    """Uniform empty cells of M without replacement (same law as sample_zero_forever), own generator."""
    n, m = M.shape
    taken = set((M.nonzero()[0].astype(np.int64) * m + M.nonzero()[1]).tolist())
    while True:
        for t in (rng.integers(0, n, 4096).astype(np.int64) * m + rng.integers(0, m, 4096)).tolist():
            if t not in taken:
                taken.add(t)
                yield divmod(t, m)


def pct(S, rows, cols, n_cand):
    v = S[rows, cols]
    block = S[rows]
    less = (block < v[:, None]).sum(1)
    eq = (block == v[:, None]).sum(1) - 1
    return (less + 0.5 * eq) / np.maximum(n_cand - 1, 1)


def rebuild(df):
    df = df.assign(rating=1.0)
    M, umap, imap = convert_to_sparse_matrix(df)
    M = M.astype('float32')
    k = min(X2.K_MAX, int(min(M.shape) / 4))
    rows, cols = umap[df.user_id].to_numpy(), imap[df.item_id].to_numpy()
    n = len(df)
    out = {s: np.zeros(n) for s in ['SC', 'SVD_heldout', 'r_corr', 'r_plain', 'r_pop']}
    for rep in X2.P_REPS:
        rng = np.random.default_rng(rep)
        parts = np.array_split(rng.permutation(n), X2.N_PARTITIONS)
        for part in parts:
            M_P = M.tolil()
            zc = zero_cells(M, rng)
            for j in part:
                nr, nc = next(zc)
                M_P[nr, nc] = M[rows[j], cols[j]]
                M_P[rows[j], cols[j]] = 0
            M_P = M_P.tocsr(); M_P.eliminate_zeros()
            np.random.seed(SVD_STATE)                       # SVD start vector only; no draw of ours uses it
            (U, s_t, Vt), Sigma, _ = compute_perturbation_impact(M, M_P, k)
            s = Sigma.diagonal()
            pr, pc = rows[part], cols[part]
            Ur, Vc = U[pr], Vt[:, pc].T
            out['SC'][part] += (1.0 - np.einsum('ij,j,ij->i', Ur, s_t, Vc)) ** 2
            out['SVD_heldout'][part] += (1.0 - np.einsum('ij,j,ij->i', Ur, s, Vc)) ** 2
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
                for name, sig in [('r_corr', s_t), ('r_plain', s), ('r_pop', None)]:
                    S = (U[uu] * sig) @ Vt if sig is not None else np.tile(pop, (len(uu), 1))
                    S = np.where(obs, np.inf, S)
                    out[name][part[sel]] += pct(S, lr, pc[sel], n_cand)
    out = {k_: v / len(X2.P_REPS) for k_, v in out.items()}
    out['S_rank_corr'] = 1 - out['r_corr']
    out['S_rank_plain'] = 1 - out['r_plain']
    out['S_rel'] = -(out['r_corr'] - out['r_pop'])
    return {k_: pd.Series(v, index=df.index) for k_, v in out.items()}


def scores(df):
    assert list(df.columns) in (X2.SCORE_COLS, X2.SCORE_COLS[:2]), df.columns
    out, sec = {}, {}
    t = time.time()
    out.update(rebuild(df))
    sec['rebuild'] = time.time() - t
    d = df.assign(rating=1.0)
    for name, f in [('SVD_insample', lambda: -SB.svd_residual_scores(d)), ('Sim', lambda: -SB.item_similarity_scores(d)),
                    ('popularity', lambda: -SB.popularity_scores(d)), ('BPR_loss', lambda: -SB.loss_pruning_scores(d)),
                    ('CE_loss', lambda: -SB.tce_selection_scores(d)),
                    ('Random', lambda: pd.Series(np.random.RandomState(0).rand(len(d)), index=d.index))]:
        t = time.time()
        out[name] = f().astype(float)
        sec[name] = time.time() - t
    return out, sec


def job(args):
    ds, cond, r, mode = args[:4]
    out_dir = args[4] if len(args) > 4 else OUT
    path = out_dir + f'scores/{ds}__{cond}.pkl'
    if os.path.exists(path):
        return
    t0 = time.time()
    tr, va, te, items = X2.load(ds)
    if cond == 'clean':
        noisy, label = tr, pd.Series(False, index=tr.index, name='injected')
    else:
        noisy, label = X2.inject(tr, va, te, r, mode)
    checks = dict(users_unchanged=bool(noisy.groupby('user_id').size().equals(tr.groupby('user_id').size())),
                  rows_unchanged=len(noisy) == len(tr), no_duplicate_pairs=not noisy.duplicated(['user_id', 'item_id']).any(),
                  injected_not_in_valid_test=not noisy[label.values].merge(pd.concat([va, te])[['user_id', 'item_id']],
                                                                           on=['user_id', 'item_id']).shape[0],
                  injected_share=float(label.mean()))
    sc, sec = scores(noisy[[c for c in X2.SCORE_COLS if c in noisy.columns]].copy())
    if cond != 'clean':
        noisy.assign(injected=label.values).to_pickle(out_dir + f'injected/{ds}__{cond}.pkl')
    pickle.dump(dict(dataset=ds, condition=cond, r=r, mode=mode, scores=pd.DataFrame(sc), label=label, seconds=sec, checks=checks,
                     total_seconds=time.time() - t0, n=len(noisy)), open(path, 'wb'))
    print(f'{ds} {cond}: {time.time() - t0:.0f}s {checks}', flush=True)


if __name__ == '__main__':
    for sub in ('scores', 'injected', 'check/scores', 'check/injected'):
        os.makedirs(OUT + sub, exist_ok=True)
    if sys.argv[1] == 'check':          # sampler check on one main dataset; written apart, never substituted
        job(('ml-1m', 'pop_r20', 0.2, 'pop', OUT + 'check/'))
        from sklearn.metrics import roc_auc_score
        new = pickle.load(open(OUT + 'check/scores/ml-1m__pop_r20.pkl', 'rb'))
        old = pickle.load(open(X2.OUT + 'scores/ml-1m__pop_r20.pkl', 'rb'))
        assert (new['label'].values == old['label'].values).all()
        y = new['label'].values
        for s in ['SC', 'SVD_heldout']:
            print(s, 'AUC new sampler', roc_auc_score(y, new['scores'][s]), 'stored', roc_auc_score(y, old['scores'][s]))
        rk = pickle.load(open('results/exp6/rank/ml-1m__pop_r20.pkl', 'rb'))['ranks']
        print('S_rank_corr AUC new', roc_auc_score(y, new['scores']['S_rank_corr']), 'stored', roc_auc_score(y, 1 - rk['corr']))
    elif sys.argv[1] == 'run':
        jobs = [(d, c, r, m) for c, r, m in CONDS for d in ADDED]
        with Pool(int(sys.argv[2])) as p:
            p.map(job, jobs, chunksize=1)
