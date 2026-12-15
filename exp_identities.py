"""
EXPLORATORY (requested 2026-12-14), no training: algebraic identities behind the metrics. All 30 datasets,
seed-0 training matrix, k = 50 (cap min(n, m)/4), p = 0.1, relocation off and on, 10 Phase 1 draws
(np.random.seed(42); library perturbation; compute_perturbation_impact; the random state saved and restored
around the extra svds(M) so the draws are the Phase 1 draws).
Per draw: s_j, s~_j (SVD of M_P, corrected), s_j(M) (svds(M, k)), u_j' D v_j with D = M - M_P, u_j' D_rem v_j
with D_rem = the removed entries only; reconstructions on the removed entries (true 1): corrected
x = (U S~ V')_ij, plain, in-sample (U_M S_M V_M')_ij; rho_k = sum_j s_j(M)^2 / nnz(M).
  1. s~_j - s_j vs u_j' D v_j (first order of ||M v_j|| = ||s_j u_j + D v_j||)
  2. sum s~^2 <= sum s(M)^2 (Ky Fan) and sum s^2 / (1 - p)^2
  3. d_spec = mean |s~ - s| vs p * mean s(M)
  4. RMSE^2 on removed entries = 1 - 2 mean(x) + mean(x^2); first-order 1 - 2 rho_k (in-sample), 1 - 2 <D_rem, M~>/|D_rem|
  5. normalised RMSE_SC (removed only) - 1 vs rho_k (1 - s), s = sum_j s~_j u_j' D_rem v_j / (p sum_j s_j(M)^2)
  6. rank one: Spearman(|v_1|, item degree), overlap of the top-100 items
  nice -n 19 python exp_identities.py run <procs>  |  report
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
from scipy.sparse.linalg import svds
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import exp1_rerun as E
import exp1_study as S
import exp1_study_analysis as A
import exp_errreadout as R

SP = E.exp1
OUT = 'results/exp4/identities/'
ALL = R.MAIN + R.ADDED
P, K, N_DRAWS = 0.1, 50, 10


def run(ds, relocate):
    tr = pickle.load(open(S.SPLITS + f'{ds}__b400k_s0.pkl', 'rb'))['train']
    M, _, _ = SP.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    M = M.astype('float32').tocsr()
    k = min(K, int(min(M.shape) / 4))
    np.random.seed(42)
    nonzero = np.array(list(zip(M.nonzero()[0], M.nonzero()[1])))
    num = int(P * len(nonzero))
    nnz = M.nnz
    deg = np.asarray(M.sum(axis=0)).ravel()
    draws, rank1 = [], None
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
        s = np.asarray(Sigma.diagonal(), float); st = np.asarray(st, float)
        o = np.argsort(-s); s, st, U, Vt = s[o], st[o], U[:, o], Vt[o]
        state = np.random.get_state()
        U_M, sM, Vt_M = svds(M, k=k)
        np.random.set_state(state)
        o = np.argsort(-sM); sM, U_M, Vt_M = sM[o], U_M[:, o], Vt_M[o]
        D = (M - M_P).tocsr()
        D_rem = csr_matrix((np.ones(len(R_nz), np.float32), (R_nz[:, 0], R_nz[:, 1])), shape=M.shape)
        uDv = np.sum(U * (D @ Vt.T), axis=0)
        uDrv = np.sum(U * (D_rem @ Vt.T), axis=0)
        r, c = R_nz[:, 0], R_nz[:, 1]
        x_c = np.einsum('ij,j,ij->i', U[r], st, Vt[:, c].T)
        x_p = np.einsum('ij,j,ij->i', U[r], s, Vt[:, c].T)
        x_m = np.einsum('ij,j,ij->i', U_M[r], sM, Vt_M[:, c].T)
        rho = float((sM ** 2).sum() / nnz)
        dd = st - s
        row = dict(
            corr_ds_uDv=float(np.corrcoef(dd, uDv)[0, 1]),
            relerr_ds_uDv=float(np.mean(np.abs(dd - uDv) / np.abs(dd))),
            relerr_ds_uDv_median=float(np.median(np.abs(dd - uDv) / np.abs(dd))),
            sum_st2=float((st ** 2).sum()), sum_sM2=float((sM ** 2).sum()), sum_s2_over=float((s ** 2).sum() / (1 - P) ** 2),
            d_spec=float(np.mean(np.abs(dd))), p_mean_sM=float(P * sM.mean()),
            rho_k=rho,
            rmse2_ins=float(np.mean((1 - x_m) ** 2)), mean_x_ins=float(x_m.mean()), mean_x2_ins=float(np.mean(x_m ** 2)),
            rmse2_corr=float(np.mean((1 - x_c) ** 2)), mean_x_corr=float(x_c.mean()), mean_x2_corr=float(np.mean(x_c ** 2)),
            DM_over_D=float((st * uDrv).sum() / len(R_nz)),
            rmse2_plain=float(np.mean((1 - x_p) ** 2)),
            s_stat=float((st * uDrv).sum() / (P * (sM ** 2).sum())),
        )
        if relocate:
            rz, cz = R_z[:, 0], R_z[:, 1]
            xz_c = np.einsum('ij,j,ij->i', U[rz], st, Vt[:, cz].T)
            xz_m = np.einsum('ij,j,ij->i', U_M[rz], sM, Vt_M[:, cz].T)
            row['norm_lib_all_entries'] = float(np.sqrt((np.sum((1 - x_c) ** 2) + np.sum(xz_c ** 2)) / (np.sum((1 - x_m) ** 2) + np.sum(xz_m ** 2))))
        draws.append(row)
        if rank1 is None:
            v1 = np.abs(Vt_M[0])
            top_v, top_d = set(np.argsort(-v1)[:100]), set(np.argsort(-deg)[:100])
            rank1 = dict(spearman_v1_degree=float(spearmanr(v1, deg)[0]), top100_overlap=len(top_v & top_d) / 100)
    return dict(k=k, draws=draws, rank1=rank1)


def job(ds):
    p = OUT + f'{ds}.json'
    if os.path.exists(p):
        return
    t0 = time.time()
    res = dict(dataset=ds, reloc_off=run(ds, False), reloc_on=run(ds, True), seconds=time.time() - t0)
    json.dump(res, open(p, 'w'))
    print(ds, f"{res['seconds']:.0f}s", flush=True)


def report():
    fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
    rows = []
    for ds in ALL:
        j = json.load(open(OUT + f'{ds}.json'))
        for mode in ['reloc_off', 'reloc_on']:
            Dd = pd.DataFrame(j[mode]['draws'])
            m = Dd.mean()
            r = dict(dataset=ds, mode=mode, ipu=fu.loc[ds, 'mean_inter_per_user'], **m.to_dict(), **j[mode]['rank1'])
            r['order_st2_le_sM2'] = float((Dd.sum_st2 <= Dd.sum_sM2 * (1 + 1e-9)).mean())
            r['order_sM2_le_s2over'] = float((Dd.sum_sM2 <= Dd.sum_s2_over).mean())
            r['norm_rmse_sc_removed'] = float(np.mean(np.sqrt(Dd.rmse2_corr / Dd.rmse2_ins)))
            r['first_order_norm'] = float(np.mean(Dd.rho_k * (1 - Dd.s_stat)))
            rows.append(r)
    T = pd.DataFrame(rows)
    print('EXPLORATORY. Identities behind the metrics, 30 datasets, k = 50, p = 0.1, 10 Phase 1 draws.\n')
    for mode in ['reloc_off', 'reloc_on']:
        X = T[T['mode'] == mode].set_index('dataset')
        print(f'\n######## {mode}\n')
        print('1. s~_j - s_j vs u_j\' D v_j (per draw over the k directions, then mean over draws)')
        print(X[['corr_ds_uDv', 'relerr_ds_uDv', 'relerr_ds_uDv_median']].describe().loc[['mean', 'min', '50%', 'max']].round(4).to_markdown())
        X['r_st2_sM2'] = X.sum_st2 / X.sum_sM2
        X['r_sM2_s2over'] = X.sum_sM2 / X.sum_s2_over
        print('\n2. Ceiling: sum s~^2 / sum s(M)^2 and sum s(M)^2 / (sum s^2 / (1-p)^2); share of draws with each ordering')
        print(X[['r_st2_sM2', 'r_sM2_s2over', 'order_st2_le_sM2', 'order_sM2_le_s2over']].describe().loc[['mean', 'min', 'max']].round(4).to_markdown())
        rel = (X.d_spec - X.p_mean_sM) / X.d_spec
        print(f"\n3. d_spec vs p * mean s(M): Spearman {spearmanr(X.d_spec, X.p_mean_sM)[0]:+.3f}; relative error (d_spec - p mean s(M)) / d_spec: "
              f"median {rel.median():+.3f}, range [{rel.min():+.3f}, {rel.max():+.3f}]")
        X['ins_first_order_err'] = X.rmse2_ins - (1 - 2 * X.rho_k)
        X['ins_first_order_relerr'] = X.ins_first_order_err / X.rmse2_ins
        X['corr_first_order'] = 1 - 2 * X.DM_over_D
        X['corr_first_order_relerr'] = (X.rmse2_corr - X.corr_first_order) / X.rmse2_corr
        X['corr_exact'] = 1 - 2 * X.mean_x_corr + X.mean_x2_corr
        X['x2_share_corr'] = X.mean_x2_corr / X.rmse2_corr
        X['x2_share_ins'] = X.mean_x2_ins / X.rmse2_ins
        print('\n4. Errors on the removed entries')
        print(X[['rmse2_ins', 'rho_k', 'ins_first_order_relerr', 'mean_x_ins', 'rmse2_corr', 'DM_over_D', 'mean_x_corr', 'corr_first_order_relerr',
                 'x2_share_ins', 'x2_share_corr']].round(4).to_markdown())
        print(f"   identity RMSE^2 = 1 - 2 mean(x) + mean(x^2): max |difference| {np.abs(X.rmse2_corr - X.corr_exact).max():.1e}; "
              f"<D_rem, M~>/|D_rem| vs mean(x): max |difference| {np.abs(X.DM_over_D - X.mean_x_corr).max():.1e}")
        print(f"   second-order share vs interactions per user: Spearman in-sample {spearmanr(X.x2_share_ins, X.ipu)[0]:+.3f}, "
              f"corrected {spearmanr(X.x2_share_corr, X.ipu)[0]:+.3f}")
        print('\n5. Normalised RMSE_SC (removed entries) - 1 vs rho_k (1 - s)')
        X['nm1'] = X.norm_rmse_sc_removed - 1
        print(f"   Spearman {spearmanr(X.nm1, X.first_order_norm)[0]:+.3f}, Pearson {np.corrcoef(X.nm1, X.first_order_norm)[0, 1]:+.3f}; "
              f"median ratio (first order / measured) {(X.first_order_norm / X.nm1).median():.3f}")
        if 'norm_lib_all_entries' in X:
            print(f"   library-style (all perturbed entries) normalised RMSE_SC vs removed-only: Spearman {spearmanr(X.norm_lib_all_entries, X.norm_rmse_sc_removed)[0]:+.3f}")
        print(X[['norm_rmse_sc_removed', 'nm1', 'rho_k', 's_stat', 'first_order_norm']].round(4).to_markdown())
        print('\n6. Rank one (M): Spearman(|v_1|, item degree) and top-100 overlap')
        print(X[['spearman_v1_degree', 'top100_overlap']].describe().loc[['mean', 'min', '50%', 'max']].round(3).to_markdown())
        if mode == 'reloc_off':
            print(X[['spearman_v1_degree', 'top100_overlap']].round(3).to_markdown())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for a_, mode in zip(ax, ['reloc_off', 'reloc_on']):
        X = T[T['mode'] == mode].set_index('dataset')
        main = X.index.isin(R.MAIN)
        a_.scatter(X.p_mean_sM[main], X.d_spec[main], color='#257de0', s=30, label='20 main')
        a_.scatter(X.p_mean_sM[~main], X.d_spec[~main], color='#f47230', s=30, label='10 added')
        lim = [0, max(X.p_mean_sM.max(), X.d_spec.max()) * 1.05]
        a_.plot(lim, lim, color='#999999', linewidth=0.8, label='y = x')
        for n_, r_ in X.iterrows():
            a_.annotate(n_[:12], (r_.p_mean_sM, r_.d_spec), xytext=(3, 2), textcoords='offset points', fontsize=5.5, color='#555555')
        a_.set_xlabel('p x mean_j s_j(M)'); a_.set_ylabel('d_spec = mean_j |s~_j - s_j|')
        a_.set_title(f"{mode.replace('_', ' ')}: Spearman {spearmanr(X.d_spec, X.p_mean_sM)[0]:+.3f}", loc='left', fontsize=10)
        a_.legend(frameon=False, fontsize=8)
        for s_ in ('top', 'right'):
            a_.spines[s_].set_visible(False)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'results/exp4/identities_dspec.{ext}', dpi=200)
    T.to_csv('results/exp4/identities_values.csv', index=False)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        os.makedirs(OUT, exist_ok=True)
        with Pool(int(sys.argv[2])) as p:
            p.map(job, ALL, chunksize=1)
    else:
        report()
