"""
EXPLORATORY, NOT PRE-SPECIFIED: sensitivity of the dataset-level predictors to the SVD rank k
(requested 2026-12-07). The primary analyses stay at k = 50.

For the 20 main datasets, same instances (all seeds) and the same calls as exp1_rerun.structural
(binary, alpha = 0, p = 0.1, 5 iterations, internal seed 42, cap k <= min(n, m) / 4 inside the
library function; effective rank with the library's own cap k <= min(n, m) - 1):
normalised RMSE_SC, d_spec, SVD RMSE, effective rank for k in {10, 20, 50, 100, 200}, and for an
adaptive k per instance = the smallest rank whose singular values hold 50% of the squared Frobenius
norm of the top-200 spectrum (top-200 also capped at min(n, m) / 4).
The k = 50 values must reproduce the stored ones exactly.

  nice -n 19 python exp1_study_ksens.py run [--procs 2]
  python exp1_study_ksens.py report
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


def predictors_k(tr, k):
    has_ts = 'timestamp' in tr.columns and tr.timestamp.notna().all()
    base = tr[['user_id', 'item_id'] + (['timestamp'] if has_ts else [])].copy()
    R, _, _ = E.exp1.convert_to_sparse_matrix(base.assign(rating=1.0))
    R = R.astype('float32')
    rmse, _, s_dist, _, rmse_svd, _, _, _ = E.exp1.analytical_structural_perturbation_v2(
        base.assign(rating=1.0), p=0.1, n_iterations=5, n_components=k, alpha=0.0, time_sampling=False)
    return dict(sc_rmse_norm=float(rmse / rmse_svd), d_spec=float(s_dist), svd_rmse=float(rmse_svd),
                effective_rank=float(E.exp1.effective_rank(R, k=k)), k_effective=min(k, int(min(R.shape) / 4)))


def adaptive_k(tr):
    R, _, _ = E.exp1.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    kmax = min(200, int(min(R.shape) / 4))
    s = np.sort(svds(R.astype(float), k=kmax, v0=np.random.RandomState(0).rand(min(R.shape)))[1])[::-1]
    c = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(c, 0.5) + 1)


def job(inst):
    path = OUTD + f'{inst}.json'
    if os.path.exists(path):
        return
    tr = pickle.load(open(S.SPLITS + f'{inst}.pkl', 'rb'))['train']
    out = dict(instance=inst)
    t = time.time()
    ka = adaptive_k(tr)
    out['adaptive_k'] = ka
    for k in KS + ([ka] if ka not in KS else []):
        t0 = time.time()
        out[f'k{k}'] = predictors_k(tr, k)
        out[f'k{k}']['seconds'] = time.time() - t0
    out['seconds'] = time.time() - t
    json.dump(out, open(path, 'w'), indent=1)
    print(inst, 'adaptive k', ka, f"{out['seconds']:.0f}s", flush=True)


def run(procs):
    os.makedirs(OUTD, exist_ok=True)
    it = pd.read_csv(A.OUT + 'instance_table_main.csv')
    insts = list(it.sort_values('items').instance)                 # small catalogs first
    with Pool(procs) as p:
        p.map(job, insts, chunksize=1)


def report():
    it = pd.read_csv(A.OUT + 'instance_table_main.csv').set_index('instance')
    res = {json.load(open(OUTD + f'{i}.json'))['instance']: json.load(open(OUTD + f'{i}.json')) for i in it.index
           if os.path.exists(OUTD + f'{i}.json')}
    assert len(res) == len(it), f'{len(res)} of {len(it)} instances done'
    stored = {'sc_rmse_norm': 'sc_rmse_norm_binary', 'd_spec': 'd_spec_binary', 'svd_rmse': 'svd_rmse_binary',
              'effective_rank': 'effective_rank_k50'}
    dev = max(abs(res[i]['k50'][m] - it.loc[i, c]) for i in res for m, c in stored.items())
    print('EXPLORATORY, NOT PRE-SPECIFIED. Rank sensitivity; primary analyses stay at k = 50.\n')
    print(f'k = 50 reproduces the stored values: max |difference| over 54 instances x 4 predictors = {dev:.2e}\n')
    rows = []
    for i, r in res.items():
        for key in [f'k{k}' for k in KS] + ['adaptive']:
            v = r[f"k{r['adaptive_k']}"] if key == 'adaptive' else r[key]
            rows.append(dict(instance=i, dataset=it.loc[i, 'dataset'], k=key, **{m: v[m] for m in stored}))
    d = pd.DataFrame(rows)
    ds = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0)
    w = d.groupby(['dataset', 'k'])[list(stored)].mean().unstack('k')
    ak = pd.Series({i: r['adaptive_k'] for i, r in res.items()})
    print('Adaptive k per dataset (per seed):')
    print(ak.groupby(it.loc[ak.index, 'dataset']).agg(lambda s: ', '.join(map(str, s))).to_markdown())
    cell = lambda r: f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')
    out = []
    for m in stored:
        for key in [f'k{k}' for k in KS] + ['adaptive']:
            x = ds[[A.PRIMARY, 'gini_item_pop', 'sparsity']].join(w[m][key].rename('x')).join(w[m]['k50'].rename('x50'))
            out.append(dict(predictor=m, k=key, vs_primary_target=cell(A.corr(x, 'x', A.PRIMARY)[0]),
                            vs_gini=cell(A.corr(x, 'x', 'gini_item_pop')[0]), vs_sparsity=cell(A.corr(x, 'x', 'sparsity')[0]),
                            vs_own_k50=cell(A.corr(x, 'x', 'x50')[0])))
    out = pd.DataFrame(out)
    out.to_csv(A.OUT + 'exploratory_k_sensitivity_main.csv', index=False)
    for m in stored:
        print(f'\n### {m}  (H1 for sc_rmse_norm, H2 for d_spec)\n')
        print(out[out.predictor == m].drop(columns='predictor').to_markdown(index=False))
    sec = pd.DataFrame([{f'k{k}': r[f'k{k}']['seconds'] for k in KS} for r in res.values()]).sum() / 3600
    print('\nCPU hours per k (all 54 instances):', sec.round(2).to_dict())


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    else:
        report()
