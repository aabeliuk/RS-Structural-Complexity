"""
EXPLORATORY, Part C (approved 2026-12-11): user level, ml-1m, yelp2022, gowalla (seed-0 instance).
(a) Per user: recovery gain of the rank-50 SVD (corrected, as C6) over most-popular on removed training
    interactions: 10 removal draws (exp4_c67.split, p = 0.1, seeds 0..9; SVD of M_R, k = 50 capped); per draw
    recall_u = removed items of u in u's top L_u candidates / L_u; gain = mean over the draws in which the user
    had removed items of (recall_SVD - recall_most-popular).
(b) Per user: test NDCG@10 gain of EASE over most-popular: EASE refitted on the seed-0 training file
    (closed form, reg_weight of the main study), scores X[u] @ B over the instance catalog (items absent from
    training score 0), the user's training and validation items excluded; most-popular as the stored reference
    (training counts, ties in catalog order). gain = NDCG_EASE - NDCG_mostpop.
Alignment: the means over users reproduce the stored EASE and most-popular test NDCG@10 of the main study.
Within each dataset: Spearman(a, b) and the partial Spearman controlling for the user's training count.
"""
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

import exp1_study as S
import exp4_c67 as C
import exp4_internal as I

DS = ['ml-1m', 'yelp2022', 'gowalla']
DISC = 1.0 / np.log2(np.arange(2, 12))


def ndcg_rows(scores, pos_sets):
    out = []
    for j, pos in enumerate(pos_sets):
        top = np.argpartition(-scores[j], 9)[:10]
        top = top[np.argsort(-scores[j][top], kind='stable')]
        hit = np.array([t in pos for t in top], float)
        out.append((hit * DISC).sum() / DISC[:min(len(pos), 10)].sum())
    return out


def run(ds):
    t0 = time.time()
    sp = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))
    tr, va, te, items = sp['train'], sp['valid'], sp['test'], list(sp['items'])
    iidx = pd.Series(np.arange(len(items)), index=items)
    users = sorted(te.user_id.unique())
    uidx = pd.Series(np.arange(len(users)), index=users)
    import scipy.sparse as sp_
    X = sp_.csr_matrix((np.ones(len(tr), np.float32), (uidx.loc[tr.user_id], iidx.loc[tr.item_id])), shape=(len(users), len(items)))
    H = sp_.csr_matrix((np.ones(len(tr) + len(va), np.float32), (uidx.loc[pd.concat([tr, va]).user_id], iidx.loc[pd.concat([tr, va]).item_id])),
                       shape=X.shape)
    reg = int(json.load(open(f'results/exp1_study/runs/{ds}__b400k_s0__EASE.json'))['ease_reg_weight'])
    t1 = time.time()
    B, dev = I.ease_B(X, reg)
    t_fit = time.time() - t1
    pos = te.groupby('user_id').item_id.agg(lambda s: set(iidx.loc[s]))
    pop = np.asarray(X.sum(axis=0)).ravel()
    mp_score = pop - np.arange(len(items)) * 1e-6 / len(items)   # ties in catalog order
    e_nd, m_nd = [], []
    for s0 in range(0, len(users), 2000):
        uu = np.arange(s0, min(s0 + 2000, len(users)))
        mask = H[uu].toarray() > 0
        sc = np.where(mask, -np.inf, X[uu] @ B)
        e_nd += ndcg_rows(sc, [pos[users[u]] for u in uu])
        sm = np.where(mask, -np.inf, np.tile(mp_score, (len(uu), 1)))
        m_nd += ndcg_rows(sm, [pos[users[u]] for u in uu])
    del B
    test = pd.DataFrame({'user': users, 'ndcg_ease': e_nd, 'ndcg_mp': m_nd}).set_index('user')
    main = json.load(open(f'results/exp1_study/runs/{ds}__b400k_s0__EASE.json'))
    inst = pd.read_csv('results/exp1_study/instances.csv').set_index('instance').loc[f'{ds}__b400k_s0']
    # (a) recovery on the training matrix (C6 matrix construction)
    M, umap, imap = C.E.exp1.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    M = M.astype(np.float64).tocsr()
    rec_rows = []
    t2 = time.time()
    for rep in range(10):
        M_R, (Rm,) = C.split(M, np.random.RandomState(rep), 1)
        k = min(50, int(min(M.shape) / 4))
        U, s, Vt = C.svd(M_R, k)
        st = C.corrected(M, M_R, s, Vt)
        popR = np.asarray(M_R.sum(axis=0)).ravel() - np.arange(M.shape[1]) * 1e-9
        ur = np.flatnonzero(np.diff(Rm.indptr))
        for s0 in range(0, len(ur), 2000):
            uu = ur[s0:s0 + 2000]
            mask = M_R[uu].toarray() > 0
            sc = np.where(mask, -np.inf, (U[uu] * st) @ Vt)
            spop = np.where(mask, -np.inf, np.tile(popR, (len(uu), 1)))
            for j, u in enumerate(uu):
                rem = Rm.indices[Rm.indptr[u]:Rm.indptr[u + 1]]
                L = len(rem)
                a = np.isin(rem, np.argpartition(-sc[j], L - 1)[:L]).mean()
                b = np.isin(rem, np.argpartition(-spop[j], L - 1)[:L]).mean()
                rec_rows.append((u, rep, a, b))
    t_rec = time.time() - t2
    R = pd.DataFrame(rec_rows, columns=['u', 'rep', 'svd', 'mp'])
    inv = pd.Series(umap.index, index=umap.values)
    g = R.groupby('u').agg(svd=('svd', 'mean'), mp=('mp', 'mean'), draws=('rep', 'count'))
    g.index = inv.loc[g.index].values
    g['rec_gain'] = g.svd - g.mp
    n_tr = tr.groupby('user_id').size()
    D = test.join(g, how='inner').join(n_tr.rename('n_train'))
    D['test_gain'] = D.ndcg_ease - D.ndcg_mp
    rho = spearmanr(D.rec_gain, D.test_gain)[0]
    rk = lambda v: rankdata(v)
    Z = np.column_stack([np.ones(len(D)), rk(D.n_train)])
    res = lambda v: rk(v) - Z @ np.linalg.lstsq(Z, rk(v), rcond=None)[0]
    prho = np.corrcoef(res(D.rec_gain), res(D.test_gain))[0, 1]
    idx = np.random.RandomState(0).randint(0, len(D), size=(500, len(D)))
    bs = [spearmanr(D.rec_gain.values[i], D.test_gain.values[i])[0] for i in idx]
    out = dict(dataset=ds, users=len(D), ease_device=dev, ease_fit_s=t_fit, recovery_s=t_rec, total_s=time.time() - t0,
               mean_ndcg_ease=float(np.mean(e_nd)), stored_ease=main['test_ndcg@10'], mean_ndcg_mp=float(np.mean(m_nd)),
               stored_mp=float(inst['mostpop_test_ndcg@10']), rho=float(rho), rho_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
               partial_rho_ntrain=float(prho), rho_rec_gain_ntrain=float(spearmanr(D.rec_gain, D.n_train)[0]),
               rho_test_gain_ntrain=float(spearmanr(D.test_gain, D.n_train)[0]), users_with_recovery_draws=int((D.draws > 0).sum()))
    D.to_csv(f'results/exp4/partC_{ds}.csv')
    json.dump(out, open(f'results/exp4/partC_{ds}.json', 'w'), indent=1)
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    for ds in sys.argv[1:] or DS:
        run(ds)
