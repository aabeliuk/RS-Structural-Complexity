"""
EXPLORATORY, NOT PRE-SPECIFIED (requested 2026-12-07). The primary analyses stay at k = 50.

1. Rank sensitivity of the dataset-level predictors. For the 20 main datasets, same instances (all
   seeds) and the same calls as exp1_rerun.structural (binary, alpha = 0, p = 0.1, 5 iterations,
   internal seed 42, cap k <= min(n, m) / 4 inside the library function; effective rank with the
   library's own cap k <= min(n, m) - 1): normalised RMSE_SC, d_spec, SVD RMSE, effective rank for
   k in {10, 20, 50, 100, 200}, and an adaptive k per instance = the smallest rank whose singular
   values hold 50% of the squared Frobenius norm of the top-200 spectrum (top-200 capped at
   min(n, m) / 4).
2. Per-component spectra. The library returns only averages, so compute_perturbation_impact is
   wrapped (recording only; no random numbers consumed) to store, per iteration, sigma (singular values
   of the perturbed matrix M_P, as used by the library) and sigma_tilde (corrected). From them:
     d_spec       = mean_j |sigma_tilde_j - sigma_j|              (library definition, reproduced)
     d_spec_rel   = mean_j |sigma_tilde_j - sigma_j| / sigma_j
     d_spec_norm  = mean_j |sigma_tilde_j - sigma_j| / mean_j sigma_j
   each computed per iteration and averaged over the 5 iterations, as the library does for d_spec.
k = 50 must reproduce the stored values exactly. Jobs: k = 50 for every instance first, then the rest.

  nice -n 19 python exp1_study_ksens.py run [procs]      |      python exp1_study_ksens.py report [k50]
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

import exp1_rerun as E
import exp1_study as S
import exp1_study_analysis as A

OUTD = S.OUT + 'ksens/'
KS = [10, 20, 50, 100, 200]
PRED = ['sc_rmse_norm', 'd_spec', 'svd_rmse', 'effective_rank', 'd_spec_rel', 'd_spec_norm']


def predictors_k(tr, k):
    has_ts = 'timestamp' in tr.columns and tr.timestamp.notna().all()
    base = tr[['user_id', 'item_id'] + (['timestamp'] if has_ts else [])].copy()
    R, _, _ = E.exp1.convert_to_sparse_matrix(base.assign(rating=1.0))
    R = R.astype('float32')
    rec = []
    orig = E.exp1.compute_perturbation_impact

    def recording(*a, **kw):
        out = orig(*a, **kw)
        rec.append((np.asarray(out[1].diagonal(), float), np.asarray(out[2].diagonal(), float)))
        return out
    E.exp1.compute_perturbation_impact = recording
    try:
        rmse, _, s_dist, _, rmse_svd, _, _, _ = E.exp1.analytical_structural_perturbation_v2(
            base.assign(rating=1.0), p=0.1, n_iterations=5, n_components=k, alpha=0.0, time_sampling=False)
    finally:
        E.exp1.compute_perturbation_impact = orig
    d = [np.mean(np.abs(st - s)) for s, st in rec]
    return dict(sc_rmse_norm=float(rmse / rmse_svd), d_spec=float(s_dist), svd_rmse=float(rmse_svd),
                effective_rank=float(E.exp1.effective_rank(R, k=k)), k_effective=min(k, int(min(R.shape) / 4)),
                d_spec_from_spectra=float(np.mean(d)),
                d_spec_rel=float(np.mean([np.mean(np.abs(st - s) / s) for s, st in rec])),
                d_spec_norm=float(np.mean([np.mean(np.abs(st - s)) / np.mean(s) for s, st in rec])),
                sigma=[s.tolist() for s, _ in rec], sigma_tilde=[st.tolist() for _, st in rec])


def adaptive_k(tr):
    R, _, _ = E.exp1.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    kmax = min(200, int(min(R.shape) / 4))
    s = np.sort(svds(R.astype(float), k=kmax, v0=np.random.RandomState(0).rand(min(R.shape)))[1])[::-1]
    c = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(c, 0.5) + 1)


def job(args):
    inst, k = args
    tr = pickle.load(open(S.SPLITS + f'{inst}.pkl', 'rb'))['train']
    if k == 'adaptive':
        path = OUTD + f'{inst}__adaptive.json'
        if not os.path.exists(path):
            json.dump(dict(instance=inst, adaptive_k=adaptive_k(tr)), open(path, 'w'))
        k = json.load(open(path))['adaptive_k']
    path = OUTD + f'{inst}__k{k}.json'
    if os.path.exists(path):
        return
    t0 = time.time()
    r = predictors_k(tr, k)
    r.update(instance=inst, k=k, seconds=time.time() - t0)
    json.dump(r, open(path, 'w'))
    print(inst, k, f"{r['seconds']:.0f}s", flush=True)


def run(procs):
    os.makedirs(OUTD, exist_ok=True)
    it = pd.read_csv(A.OUT + 'instance_table_main.csv').sort_values('items')
    insts = list(it.instance)
    jobs = [(i, 50) for i in insts] + [(i, k) for k in [10, 20, 100, 200] for i in insts] + [(i, 'adaptive') for i in insts]
    with Pool(procs) as p:
        p.map(job, jobs, chunksize=1)


def table(keys):
    it = pd.read_csv(A.OUT + 'instance_table_main.csv').set_index('instance')
    rows = []
    for i in it.index:
        ad = OUTD + f'{i}__adaptive.json'
        ak = json.load(open(ad))['adaptive_k'] if os.path.exists(ad) else None
        for key in keys:
            k = ak if key == 'adaptive' else int(key[1:])
            p = OUTD + f'{i}__k{k}.json'
            if k is None or not os.path.exists(p):
                continue
            r = json.load(open(p))
            rows.append(dict(instance=i, dataset=it.loc[i, 'dataset'], key=key, k=k, **{m: r[m] for m in PRED},
                             d_spec_from_spectra=r['d_spec_from_spectra']))
    return it, pd.DataFrame(rows)


def cell(r):
    return f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')


def report(k50_only=False):
    keys = ['k50'] if k50_only else [f'k{k}' for k in KS] + ['adaptive']
    it, d = table(keys)
    print('EXPLORATORY, NOT PRE-SPECIFIED. Primary analyses stay at k = 50.\n')
    x50 = d[d.key == 'k50'].set_index('instance')
    stored = {'sc_rmse_norm': 'sc_rmse_norm_binary', 'd_spec': 'd_spec_binary', 'svd_rmse': 'svd_rmse_binary',
              'effective_rank': 'effective_rank_k50'}
    dev = max((x50[m] - it.loc[x50.index, c]).abs().max() for m, c in stored.items())
    dev2 = (x50.d_spec - x50.d_spec_from_spectra).abs().max()
    print(f'k = 50, {len(x50)} instances: max |difference| from the stored predictors {dev:.1e}; '
          f'd_spec recomputed from the recorded spectra vs the library value {dev2:.1e}\n')
    ds = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0)
    w = d.groupby(['dataset', 'key'])[PRED].mean().unstack('key')
    out = []
    for m in PRED:
        for key in keys:
            if key not in w[m] or w[m][key].notna().sum() < len(ds):
                continue
            x = ds[[A.PRIMARY, 'best_test_ndcg@10', 'gini_item_pop', 'sparsity', 'mean_inter_per_user', 'd_spec_binary']] \
                .join(w[m][key].rename('x')).join(w[m]['k50'].rename('x50'))
            row = dict(predictor=m, k=key, primary_target=cell(A.corr(x, 'x', A.PRIMARY)[0]),
                       raw_ndcg10_exploratory=cell(A.corr(x, 'x', 'best_test_ndcg@10')[0]),
                       gini=cell(A.corr(x, 'x', 'gini_item_pop')[0]), sparsity=cell(A.corr(x, 'x', 'sparsity')[0]),
                       inter_per_user=cell(A.corr(x, 'x', 'mean_inter_per_user')[0]),
                       original_d_spec_k50=cell(A.corr(x, 'x', 'd_spec_binary')[0]))
            if key != 'k50':
                row['own_k50_version'] = cell(A.corr(x, 'x', 'x50')[0])
            out.append(row)
    out = pd.DataFrame(out)
    out.to_csv(A.OUT + f'exploratory_k_sensitivity_main{"_k50" if k50_only else ""}.csv', index=False)
    for m in PRED:
        print(f'\n### {m}\n')
        print(out[out.predictor == m].drop(columns='predictor').to_markdown(index=False))
    if not k50_only:
        ak = d[d.key == 'adaptive'].groupby('dataset').k.agg(lambda s: ', '.join(map(str, s)))
        print('\nAdaptive k per dataset (per seed):\n' + ak.to_markdown())


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    else:
        report(k50_only=len(sys.argv) > 2 and sys.argv[2] == 'k50')
