"""
Experiment 9 (EXP9_DESIGN.md, 7bbf06f): the correction-only reconstruction as a recommender.
  python exp9.py evalcheck [ds...]          evaluator on popularity scores vs stored most-popular values
  python exp9.py run <procs> <variants> ds...   variants: off | on | off,on  (PureSVD always)
  python exp9.py step1                      reproduction check (lastfm, ml-1m)
Outputs: results/exp9/runs/<ds>__puresvd.json, <ds>__<variant>.json. Nothing else is written outside results/exp9.
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import exp1_study_analysis as A
import exp4_partB as B
import exp5
import exp_csweep as CS

SP = exp5.SP
OUT = 'results/exp9/'
RUNS = OUT + 'runs/'
MAIN, ADDED = list(exp5.MAIN), list(exp5.ADDED)
KS = [10, 20, 50, 100, 200, 500, 1000, 2000]
DENSE_MAX = 6000
N_PERT, P = 3, 0.1
BLOCK = 1000
DISC = 1.0 / np.log2(np.arange(2, 22))


# ------------------------------------------------------------------ data and evaluator
class Instance:
    def __init__(self, ds):
        sp = pickle.load(open(f'results/exp1_study/splits/{ds}__b400k_s0.pkl', 'rb'))
        self.ds, self.sp = ds, sp
        tr, va, te = sp['train'], sp['valid'], sp['test']
        M, umap, imap = SP.convert_to_sparse_matrix(tr[['user_id', 'item_id']].assign(rating=1.0))
        self.M = M.astype('float32').tocsr()
        self.umap, self.imap = umap, imap
        cat = pd.Index(sp['items'])
        self.ncat = len(cat)
        self.col2cat = cat.get_indexer(imap.index)                     # matrix column -> catalog position
        assert (self.col2cat >= 0).all()
        assert set(va.user_id) <= set(umap.index) and set(te.user_id) <= set(umap.index)
        n = self.M.shape[0]

        def csr(df):
            from scipy.sparse import csr_matrix
            r = umap.loc[df.user_id].to_numpy(); c = cat.get_indexer(df.item_id)
            X = csr_matrix((np.ones(len(r), bool), (r, c)), shape=(n, self.ncat)); X.sum_duplicates()
            return X.astype(bool)
        self.TR, self.VA, self.TE = csr(tr), csr(va), csr(te)
        self.splits = {'valid': (self.VA, self.TR), 'test': (self.TE, self.TR + self.VA)}
        self.users = {s: np.flatnonzero(np.diff(pos.indptr) > 0) for s, (pos, _) in self.splits.items()}

    def cat_scores(self, S, rows):
        """matrix-column scores (len(rows) x m) -> catalog order, items absent from training = 0."""
        C = np.zeros((len(rows), self.ncat), np.float32)
        C[:, self.col2cat] = S
        return C


def topk(S, K=20):
    """Exact stable top-K per row (ties by catalog order), S already masked with -inf."""
    part = np.argpartition(-S, K - 1, axis=1)[:, :K]
    vals = np.take_along_axis(S, part, 1)
    o = np.argsort(part, axis=1); part = np.take_along_axis(part, o, 1); vals = np.take_along_axis(vals, o, 1)
    o = np.argsort(-vals, axis=1, kind='stable'); part = np.take_along_axis(part, o, 1); vals = np.take_along_axis(vals, o, 1)
    t = vals[:, -1]
    bad = np.flatnonzero((S == t[:, None]).sum(1) > (vals == t[:, None]).sum(1))   # tied items left out at the boundary
    for i in bad:
        s = S[i]
        gt = np.flatnonzero(s > t[i]); gt = gt[np.argsort(-s[gt], kind='stable')]
        eq = np.flatnonzero(s == t[i])[:K - len(gt)]
        part[i] = np.concatenate([gt, eq])
    return part


def metrics_block(inst, C, rows, split):
    """Sums over the users of `rows` that have positives in `split`: ndcg10, recall10, ndcg20, count, tied users.
    Tied user (amendment 2 safeguard): max - min of the candidate scores <= 1e-9 x the range of the user's scores over
    the whole catalog (or that range is 0)."""
    pos, hist = inst.splits[split]
    Pb = pos[rows].toarray(); Hb = hist[rows].toarray()
    keep = Pb.any(1)
    if not keep.any():
        return np.zeros(5)
    C, Pb, Hb = C[keep], Pb[keep], Hb[keep]
    cand = ~(Hb & ~Pb)
    spread = np.where(cand, C, -np.inf).max(1) - np.where(cand, C, np.inf).min(1)
    rng = C.max(1) - C.min(1)
    tied = int(((spread <= 1e-9 * rng) | (rng == 0)).sum())
    S = np.where(Hb & ~Pb, -np.inf, C)
    top = topk(S, 20)
    hit = np.take_along_axis(Pb, top, 1).astype(float)
    npos = Pb.sum(1)
    idcg10 = np.array([DISC[:min(p, 10)].sum() for p in npos]); idcg20 = np.array([DISC[:min(p, 20)].sum() for p in npos])
    nd10 = (hit[:, :10] * DISC[:10]).sum(1) / idcg10
    nd20 = (hit * DISC[:20]).sum(1) / idcg20
    rc10 = hit[:, :10].sum(1) / npos
    return np.array([nd10.sum(), rc10.sum(), nd20.sum(), len(npos), tied])


def evaluate_scores(inst, score_fn, labels):
    """score_fn(rows) yields (label, matrix-column scores) for every label; returns {label: {split: metrics}}."""
    acc = {l: {s: np.zeros(5) for s in inst.splits} for l in labels}
    users = np.union1d(inst.users['valid'], inst.users['test'])
    for b0 in range(0, len(users), BLOCK):
        rows = users[b0:b0 + BLOCK]
        for lab, S in score_fn(rows):
            C = inst.cat_scores(S, rows)
            for s in inst.splits:
                acc[lab][s] += metrics_block(inst, C, rows, s)
    out = {}
    for l in labels:
        out[l] = {}
        for s in inst.splits:
            a = acc[l][s]
            out[l][s] = {'ndcg@10': a[0] / a[3], 'recall@10': a[1] / a[3], 'ndcg@20': a[2] / a[3], 'n_users': int(a[3]),
                         'tied_share': a[4] / a[3], 'undefined': bool(a[4] / a[3] > 0.01)}
    return out


def evalcheck(names):
    t = pd.read_csv(A.OUT + 'instance_table_followup.csv').set_index('instance')
    rows = []
    for ds in names:
        inst = Instance(ds)
        pop = np.asarray(inst.M.sum(axis=0)).ravel().astype(np.float32)
        r = evaluate_scores(inst, lambda rows: [('pop', np.tile(pop, (len(rows), 1)))], ['pop'])['pop']
        st = t.loc[f'{ds}__b400k_s0']
        d = {f'{s} {m}': abs(r[s][m] - st[f'mostpop_{s}_{m}']) for s in ('valid', 'test') for m in ('ndcg@10', 'recall@10', 'ndcg@20')}
        rows.append(dict(dataset=ds, max_abs_diff=max(d.values()), worst=max(d, key=d.get)))
        print(ds, f"{max(d.values()):.1e}", flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ decompositions
NO_FULL = ('puresvd', 'uncorrected')       # amendment 2: undefined at full rank (all candidates tied); not computed


def ranks(mn):
    """Amendment 2: grid values strictly below min(n, m); full rank (dense datasets) for (c)-(e) only."""
    ks = [k for k in KS if k < mn]
    labels = {k: str(k) for k in ks}
    if mn <= DENSE_MAX:
        ks.append(mn); labels[mn] = 'full'
    return ks, labels


def k_max(mn):
    return max(k for k in KS if k < mn)


def decompose(Mx, mn):
    kref = mn if mn <= DENSE_MAX else min(2000, mn - 1)
    U, s, Vt = CS.reference(Mx.tocsr(), kref)
    return U, np.asarray(s, float), Vt


def perturbations(inst, relocate):
    """Draws 0..N_PERT-1 of the readout study (off) / SC_rank draws (on): same random stream, incl. the in-stream SVD."""
    M = inst.M
    mn = min(M.shape)
    Md = M.astype(float)
    np.random.seed(42)
    nonzero = np.array(list(zip(M.nonzero()[0], M.nonzero()[1])))
    num = int(P * len(nonzero))
    out = []
    for d in range(N_PERT):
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
            for a in R_nz:
                M_P[a[0], a[1]] = 0
        M_P = M_P.tocsr(); M_P.eliminate_zeros()
        t0 = time.time()
        (U5, st5, Vt5), Sig5, _ = SP.compute_perturbation_impact(M, M_P, min(50, int(mn / 4)), timing_flag=False)
        state = np.random.get_state()
        pop = np.asarray(M_P.sum(axis=0)).ravel().astype(float)
        s5 = np.asarray(Sig5.diagonal(), float)
        instream = B.pooled(M_P, R_nz, U5, Vt5, {'plain': s5, 'corrected': np.asarray(st5, float)}, pop)
        t1 = time.time()
        U, s, Vt = decompose(M_P, mn)
        t2 = time.time()
        MV = Md @ Vt.T
        st = np.sqrt((MV ** 2).sum(axis=0)); del MV
        DM = (Md - M_P.astype(float)).tocsr()
        e = (U * (DM @ Vt.T)).sum(axis=0)
        np.random.set_state(state)
        out.append(dict(U=U.astype(np.float32), Vt=Vt.astype(np.float32), w={'uncorrected': s, 'corrected': st,
                        'correction_only': st - s, 'holdout_bilinear': e}, M_P=M_P, R_nz=R_nz, pop=pop,
                        instream=instream, sec_instream=t1 - t0, sec_decomp=t2 - t1))
    return out


def recovery(pert, k, full=False):
    """Pooled recovery (exp4_partB.pooled) of the hidden interactions at rank k, one perturbation (no (b) at full rank)."""
    w = {n: v[:k] for n, v in pert['w'].items() if not (full and n in NO_FULL)}
    return B.pooled(pert['M_P'], pert['R_nz'], pert['U'][:, :k].astype(float), pert['Vt'][:k].astype(float), w, pert['pop'])


def scorer(dec, ks, full_k=None):
    """dec: list of (U, Vt, {method: w}); yields (f'{method}|{k}', sum over decompositions of U_k diag(w) V_k') per rank;
    (a) and (b) are not scored at full rank (amendment 2)."""
    methods = list(dec[0][2])
    use = lambda m, k: not (k == full_k and m in NO_FULL)

    def fn(rows):
        acc = {m: None for m in methods}
        prev = 0
        for k in ks:
            for m in [m for m in methods if use(m, k)]:
                add = sum((U[rows, prev:k] * w[m][prev:k].astype(np.float32)) @ Vt[prev:k] for U, Vt, w in dec)
                acc[m] = add if acc[m] is None else acc[m] + add
                yield f'{m}|{k}', acc[m]
            prev = k
    return fn, [f'{m}|{k}' for k in ks for m in methods if use(m, k)]


def job(arg):
    ds, variants = arg
    os.makedirs(RUNS, exist_ok=True)
    t_all = time.time()
    inst = Instance(ds)
    mn = min(inst.M.shape)
    ks, lab = ranks(mn)
    full_k = mn if mn <= DENSE_MAX else None
    km = k_max(mn)
    p = RUNS + f'{ds}__puresvd.json'
    if not os.path.exists(p):
        t0 = time.time()
        U, s, Vt = decompose(inst.M, mn)
        t1 = time.time()
        fn, labels = scorer([(U.astype(np.float32), Vt.astype(np.float32), {'puresvd': s})], ks, full_k)
        r = evaluate_scores(inst, fn, labels)
        json.dump(dict(dataset=ds, shape=list(inst.M.shape), ks={str(k): lab[k] for k in ks}, k_max=km,
                       metrics={l.split('|')[0] + '|' + lab[int(l.split('|')[1])]: v for l, v in r.items()},
                       sec_decomp=t1 - t0, sec_eval=time.time() - t1), open(p, 'w'), indent=1)
        print(ds, 'puresvd', f'{time.time() - t0:.0f}s', flush=True)
        del U, Vt
    for v in variants:
        p = RUNS + f'{ds}__{v}.json'
        if os.path.exists(p):
            continue
        t0 = time.time()
        pert = perturbations(inst, v == 'on')
        t1 = time.time()
        rec = []
        for d in pert:
            row = {'instream_k50': d['instream']}
            for k in sorted({50, km}):                      # k = 50 and k_max (amendment 2)
                row[lab[k]] = recovery(d, k)
            if full_k:
                row['full'] = recovery(d, full_k, full=True)
            rec.append(row)
        t2 = time.time()
        fn, labels = scorer([(d['U'], d['Vt'], d['w']) for d in pert], ks, full_k)
        r = evaluate_scores(inst, fn, labels)
        json.dump(dict(dataset=ds, variant=v, shape=list(inst.M.shape), ks={str(k): lab[k] for k in ks}, k_max=km,
                       metrics={l.split('|')[0] + '|' + lab[int(l.split('|')[1])]: x for l, x in r.items()}, recovery=rec,
                       sec_perturb_decomp=t1 - t0, sec_decomp=[d['sec_decomp'] for d in pert], sec_recovery=t2 - t1,
                       sec_eval=time.time() - t2), open(p, 'w'), indent=1)
        print(ds, v, f'{time.time() - t0:.0f}s', flush=True)
        del pert
    with open(OUT + 'timing.log', 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {ds} {','.join(variants)} {time.time() - t_all:.0f}s\n")


# ------------------------------------------------------------------ step 1
def step1():
    out = []
    t = pd.read_csv(A.OUT + 'instance_table_followup.csv').set_index('instance')
    for ds in ['lastfm', 'ml-1m']:
        ps = json.load(open(OUT + f'step1_runs/{ds}__puresvd.json'))['metrics']
        inst = f'{ds}__b400k_s0'
        st = lambda m: json.load(open(f'results/exp1_study/runs/{inst}__{m}.json'))['test_ndcg@10']
        print(f"{ds}: PureSVD k = 50 test NDCG@10 {ps['puresvd|50']['test']['ndcg@10']:.4f}; best k (valid) "
              f"{max((v['valid']['ndcg@10'], k) for k, v in ps.items())[1]}; stored: EASE {st('EASE'):.4f}, ItemKNN {st('ItemKNN'):.4f}, "
              f"best of 15 {t.loc[inst, 'best_test_ndcg@10']:.4f} ({t.loc[inst, 'best_model']}), most-popular {t.loc[inst, 'mostpop_test_ndcg@10']:.4f}")
        on = json.load(open(OUT + f'step1_runs/{ds}__on.json'))['recovery']
        off = json.load(open(OUT + f'step1_runs/{ds}__off.json'))['recovery']
        cs = pd.DataFrame(json.load(open(f'results/exp4/csweep/{ds}.json'))['rows'])
        ksw = json.load(open('results/exp4/ksweep/lastfm.json' if ds == 'lastfm' else 'results/exp4/ksweep2/ml-1m.json'))['draws']
        ro = json.load(open(f'results/exp4/readouts/{ds}.json'))['reloc_off']['draws']
        for d in range(N_PERT):
            for kl in ['50', 'full']:
                c = cs[(cs.draw == d) & (cs.k == kl) & (cs.source == 'reference')].iloc[0]
                out.append(dict(dataset=ds, draw=d, k=kl, score='(b) uncorrected', new=on[d][kl]['uncorrected'], stored=c.rec_plain, source='csweep'))
                out.append(dict(dataset=ds, draw=d, k=kl, score='(c) corrected', new=on[d][kl]['corrected'], stored=c.rec_corrected, source='csweep'))
                if d < len(ksw[kl]):
                    out.append(dict(dataset=ds, draw=d, k=kl, score='(d) correction-only', new=on[d][kl]['correction_only'],
                                    stored=ksw[kl][d]['correction_only'], source='ksweep'))
            for sc, key in [('corrected', 'corrected'), ('plain', 'uncorrected')]:
                out.append(dict(dataset=ds, draw=d, k='50 in-stream', score=f'relocation off, {key}', new=off[d]['instream_k50'][sc],
                                stored=ro[d][sc]['R1mic'], source='readouts'))
    X = pd.DataFrame(out)
    X['abs_diff'] = (X.new - X.stored).abs()
    return X


if __name__ == '__main__':
    os.makedirs(RUNS, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == 'evalcheck':
        print(evalcheck(sys.argv[2:] or MAIN + ADDED).to_markdown(index=False, floatfmt='.1e'))
    elif cmd == 'run':
        procs, variants = int(sys.argv[2]), sys.argv[3].split(',')
        with Pool(procs) as p:
            p.map(job, [(d, variants) for d in sys.argv[4:]], chunksize=1)
    elif cmd == 'step1':
        X = step1()
        print(X.to_markdown(index=False, floatfmt='.6f'))
        print(f'\nmax |difference| = {X.abs_diff.max():.2e} over {len(X)} comparisons')
        X.to_csv(OUT + 'step1_recovery_check.csv', index=False)
