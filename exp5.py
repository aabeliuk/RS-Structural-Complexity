"""
Experiment 5 (EXP5_DESIGN.md, 776c109): H11, H12, H13. No model training.
  python exp5.py check | run <procs> | report
"""
import glob
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, binomtest, ttest_1samp
from sklearn.metrics import roc_auc_score

import exp1_rerun as E
import exp1_study_analysis as A
import exp4_partB as B
import exp4_ksweep as K

SP = E.exp1
OUT = 'results/exp5/'
MAIN = ['Amazon_Books', 'Amazon_Grocery_and_Gourmet_Food', 'Amazon_Movies_and_TV', 'BeerAdvocate', 'Behance',
        'DianPing', 'Food', 'GoodReads', 'RateBeer', 'RentTheRunway', 'Twitch-100k', 'anime', 'book-crossing',
        'lastfm', 'ml-1m', 'netflix', 'pinterest', 'steam', 'yahoo-music', 'yelp2022']
ADDED = ['gowalla', 'foursquare_TKY', 'tmall-buy', 'retailrocket-view', 'ta-feng', 'mind', 'Amazon_Electronics',
         'KGRec-music', 'Amazon_Clothing_Shoes_and_Jewelry', 'Alibaba-iFashion']
B_ = 2000


def metric_df(tr, n_draws=5):
    """Phase 2 variant on a training file: mean over draws of log(R1mic corrected / R1mic popularity)."""
    M, _, _ = SP.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
    M = M.astype('float32').tocsr()
    k = min(50, int(min(M.shape) / 4))
    np.random.seed(42)
    nonzero = np.array(list(zip(M.nonzero()[0], M.nonzero()[1])))
    num = int(0.1 * len(nonzero))
    vals = []
    for _ in range(n_draws):
        sel = np.random.choice(nonzero.shape[0], num, replace=False)
        R_nz = nonzero[sel]
        M_P = M.tolil()
        itr = SP.sample_zero_forever(M)
        R_z = np.array([next(itr) for _ in range(num)])
        for a, b in zip(R_nz, R_z):
            M_P[b[0], b[1]] = M[a[0], a[1]]
            M_P[a[0], a[1]] = 0
        M_P = M_P.tocsr(); M_P.eliminate_zeros()
        (U, st, Vt), Sigma, _ = SP.compute_perturbation_impact(M, M_P, k, timing_flag=False)
        pop = np.asarray(M_P.sum(axis=0)).ravel().astype(float)
        r = B.pooled(M_P, R_nz, U, Vt, {'corrected': np.asarray(st, float)}, pop)
        vals.append(np.log(r['corrected'] / r['pop']))
    return float(np.mean(vals)), [float(v) for v in vals], k


def stored_metric(ds):
    if ds in MAIN:
        dr = json.load(open(f'results/exp4/readouts/{ds}.json'))['reloc_on']['draws'][:5]
    else:
        dr = json.load(open(f'results/exp4/readouts_phase2/{ds}.json'))['reloc_on']['draws'][:5]
    return float(np.mean([np.log(x['corrected']['R1mic'] / x['pop']['R1mic']) for x in dr]))


def check():
    for ds in ['lastfm', 'mind']:
        tr = pickle.load(open(f'results/exp1_study/splits/{ds}__b400k_s0.pkl', 'rb'))['train']
        m, _, _ = metric_df(tr)
        print(f'{ds}: recomputed {m!r} stored (first 5 draws) {stored_metric(ds)!r} |diff| {abs(m - stored_metric(ds)):.1e}')


def tasks():
    t = []
    for d in MAIN:
        for f in sorted(glob.glob(f'results/exp1_rerun/splits/{d}_sample*.pkl')):
            t.append(('100k', d, f))
        for s in (0, 1, 2):
            f = f'results/exp1_study/splits/{d}__b400k_s{s}.pkl'
            if os.path.exists(f):
                t.append(('400k', d, f))
        f = f'results/exp1_study/splits/{d}__full.pkl'
        if os.path.exists(f):
            t.append(('full', d, f))
    return t


def job(task):
    kind, d, f = task
    out = OUT + 'metric/' + os.path.basename(f).replace('.pkl', '.json')
    if os.path.exists(out):
        return
    tr = pickle.load(open(f, 'rb'))['train']
    m, v, k = metric_df(tr)
    json.dump(dict(kind=kind, dataset=d, file=f, metric=m, draws=v, k=k, n_train=len(tr)), open(out, 'w'))
    print(kind, os.path.basename(f), f'{m:+.4f}', flush=True)


def boot_rho(x, y):
    x, y = np.asarray(x), np.asarray(y)
    idx = np.random.RandomState(0).randint(0, len(x), size=(B_, len(x)))
    b = [spearmanr(x[i], y[i])[0] for i in idx]
    return np.nanpercentile(b, [2.5, 97.5])


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def report():
    print('EXPERIMENT 5 (pre-specified, EXP5_DESIGN.md 776c109).\n')
    metric = pd.Series({d: stored_metric(d) for d in MAIN + ADDED}, name='metric')
    # ---------------- H11
    fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
    it = pd.read_csv(A.OUT + 'instance_table_followup.csv').set_index('instance')
    models = json.load(open(A.OUT + 'model_sets.json'))['followup']
    rows = []
    for inst, r in it.iterrows():
        g = []
        for m in models:
            j = json.load(open(f'results/exp1_study/runs/{inst}__{m}.json'))
            g.append(j['test_ndcg@10'])
        g = np.array(g); mp = r['mostpop_test_ndcg@10']
        rows.append(dict(dataset=r.dataset, spread=np.std(np.log(g / mp), ddof=1), n_beat=int((g > 1.05 * mp).sum())))
    H = pd.DataFrame(rows).groupby('dataset').mean().join(metric).join(fu[['gini_item_pop', 'sparsity']])
    assert len(H) == 30
    res = []
    for y in ['spread', 'n_beat']:
        r, p = spearmanr(H.metric, H[y], alternative='greater')
        lo, hi = boot_rho(H.metric, H[y])
        pg, _ = A.corr(H, 'metric', y, ['gini_item_pop'])
        ps, _ = A.corr(H, 'metric', y, ['sparsity'])
        res.append(dict(outcome=y, rho=r, ci_lo=lo, ci_hi=hi, p_one_sided=p, partial_gini=pg['rho'], partial_gini_ci=f"[{pg['lo']:+.2f}, {pg['hi']:+.2f}]",
                        partial_sparsity=ps['rho'], partial_sparsity_ci=f"[{ps['lo']:+.2f}, {ps['hi']:+.2f}]"))
    R11 = pd.DataFrame(res); R11['p_holm'] = holm(R11.p_one_sided.values); R11['supported'] = (R11.p_holm < 0.05) & (R11.rho > 0)
    print('H11 (benchmark discrimination), 30 datasets, one-sided Spearman, Holm over two\n')
    print(R11.to_markdown(index=False, floatfmt='.4f'))
    print('\nPer dataset:\n' + H[['metric', 'spread', 'n_beat']].sort_values('metric').round(3).to_markdown())
    # ---------------- H12
    J = pd.DataFrame([json.load(open(f)) for f in glob.glob(OUT + 'metric/*.json')])
    Mt = J.groupby(['dataset', 'kind']).metric.mean().unstack()
    chk = J[(J.kind == '400k') & J.file.str.endswith('_s0.pkl')].set_index('dataset').metric
    dev = max(abs(chk[d] - metric[d]) for d in chk.index)
    rr = pd.read_csv('results/exp1_rerun/relative/per_instance_best-of.csv')
    g100 = rr.groupby('dataset')['y|log(best/mostpop)|ndcg'].mean()
    g400 = pd.read_csv(A.OUT + 'dataset_table_main.csv', index_col=0)[A.PRIMARY]
    gfull = pd.read_csv(A.OUT + 'dataset_table_arm1.csv', index_col=0)[A.PRIMARY]
    X = Mt.join(g100.rename('gain_100k')).join(g400.rename('gain_400k')).join(gfull.rename('gain_full'))
    X = X.loc[MAIN]
    X['d_metric'] = X['400k'] - X['100k']
    X['d_gain'] = X.gain_400k - X.gain_100k
    n_pos = int((X.d_metric > 0).sum()); n = int(X.d_metric.notna().sum())
    p_sign = binomtest(n_pos, n, 0.5, alternative='greater').pvalue
    r, p_rho = spearmanr(X.d_metric, X.d_gain, alternative='greater')
    lo, hi = boot_rho(X.d_metric, X.d_gain)
    md = X.d_metric.values
    mb = md[np.random.RandomState(0).randint(0, len(md), size=(B_, len(md)))].mean(axis=1)
    ph = holm(np.array([p_sign, p_rho]))
    print(f'\nH12 (subsample check), {n} datasets. Check: 400k seed-0 metric recomputed vs stored, max |diff| {dev:.1e}\n')
    print(pd.DataFrame([
        dict(test='sign test, metric(400k) - metric(100k) > 0', estimate=f'{n_pos}/{n} positive; mean diff {md.mean():+.3f} [{np.percentile(mb, 2.5):+.3f}, {np.percentile(mb, 97.5):+.3f}]',
             p_one_sided=p_sign, p_holm=ph[0], supported=ph[0] < 0.05),
        dict(test='Spearman(d metric, d gain)', estimate=f'{r:+.3f} [{lo:+.2f}, {hi:+.2f}]', p_one_sided=p_rho, p_holm=ph[1], supported=(ph[1] < 0.05) and r > 0)
    ]).to_markdown(index=False, floatfmt='.4f'))
    F = X.dropna(subset=['full'])
    print(f"\nFull size (descriptive, {len(F)} datasets): metric(full) - metric(400k) mean {(F['full'] - F['400k']).mean():+.3f}, "
          f"positive on {int(((F['full'] - F['400k']) > 0).sum())}/{len(F)}; gain(full) - gain(400k) mean {(F.gain_full - F.gain_400k).mean():+.3f}")
    print('\nPer dataset:\n' + X[['100k', '400k', 'full', 'gain_100k', 'gain_400k', 'gain_full', 'd_metric', 'd_gain']].round(3).to_markdown())
    # ---------------- H13
    print('\nH13 (natural noise)')
    qual, excl = [], []
    for d in MAIN:
        tr = pickle.load(open(f'results/exp1_study/splits/{d}__b400k_s0.pkl', 'rb'))['train']
        r_ = pd.to_numeric(tr.rating, errors='coerce')
        u = sorted(r_.unique())
        if len(u) <= 1:
            excl.append((d, 'no ratings in the training file'))
        elif u == [1, 2, 3, 4, 5] or set(u) <= {1, 2, 3, 4, 5}:
            qual.append(d)
        else:
            excl.append((d, f'scale {min(u):g}-{max(u):g}'))
    print(f'Qualifying datasets (1-5 star scale, stored scores): {len(qual)} -> {qual}')
    print('Excluded: ' + '; '.join(f'{d} ({w})' for d, w in excl) + '\n')
    SC = ['SC', 'SVD_heldout', 'SVD_insample', 'CE_loss', 'Sim', 'popularity']
    rows = []
    for d in qual:
        tr = pickle.load(open(f'results/exp1_study/splits/{d}__b400k_s0.pkl', 'rb'))['train'].reset_index(drop=True)
        sc = pickle.load(open(f'results/exp2/scores/{d}__clean.pkl', 'rb'))
        assert sc['n'] == len(tr)
        y = (pd.to_numeric(tr.rating) < 3).astype(int).values
        rows.append(dict(dataset=d, share_noise=y.mean(), **{s: roc_auc_score(y, sc['scores'][s].values) for s in SC}))
    D = pd.DataFrame(rows).set_index('dataset')
    a = D.SC.values
    mb = a[np.random.RandomState(0).randint(0, len(a), size=(B_, len(a)))].mean(axis=1)
    lo, hi = np.percentile(mb, [2.5, 97.5])
    p13 = ttest_1samp(a - 0.5, 0, alternative='greater').pvalue
    print(pd.DataFrame([dict(test='mean AUC(SC) > 0.5', n=len(a), estimate=a.mean(), ci_lo=lo, ci_hi=hi, p_one_sided=p13, supported=lo > 0.5)]).to_markdown(index=False, floatfmt='.4f'))
    print('\nPer dataset AUC (descriptive baselines; higher score = noise):\n' + D.round(4).to_markdown())
    print('\nMean AUC per score and SC minus each (paired, bootstrap):')
    for s in SC[1:]:
        dd = D.SC - D[s]
        b = dd.values[np.random.RandomState(0).randint(0, len(dd), size=(B_, len(dd)))].mean(axis=1)
        print(f'  {s}: mean AUC {D[s].mean():.4f}; SC - {s} {dd.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]')
    for nm, T_ in [('H11', R11), ('H12', X), ('H13', D)]:
        T_.to_csv(OUT + f'{nm}.csv')


if __name__ == '__main__':
    os.makedirs(OUT + 'metric', exist_ok=True)
    if sys.argv[1] == 'check':
        check()
    elif sys.argv[1] == 'run':
        with Pool(int(sys.argv[2])) as p:
            p.map(job, tasks(), chunksize=1)
    else:
        report()
