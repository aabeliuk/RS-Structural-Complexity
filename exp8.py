"""
Experiment 8 (EXP8_DESIGN.md, acf98c4), EXPLORATORY: the perturbation-size sweep (exp4_stability.py) and the
alternative ranking readouts (exp4_readouts.py) on the 10 added datasets, code unchanged (dataset guard widened,
output folder changed). No training.
  python exp8.py repro <procs>   re-run both on lastfm and ml-1m into results/exp8/repro/, compare with the stored JSON
  python exp8.py run <procs>     both analyses on the 10 added -> results/exp8/stability/, results/exp8/readouts/
  python exp8.py report          results/exp8/report.md (stdout), combined 30-dataset CSVs
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import exp1_study_analysis as A
import exp4_readouts as R
import exp4_stability as ST
import exp5

MAIN, ADDED = list(exp5.MAIN), list(exp5.ADDED)
ALL = MAIN + ADDED
ST.MAIN = ALL                      # guards widened (EXP8_DESIGN); nothing else in the two modules changes
R.MAIN = ALL
OUT = 'results/exp8/'
REPRO = ['lastfm', 'ml-1m']


def task(arg):
    kind, ds, out = arg
    t0 = time.time()
    if kind == 'stability':
        ST.OUT = out
        ST.job(ds)
    else:
        R.OUT = out
        R.job(ds)
    with open(OUT + 'timing.log', 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {kind} {ds} {out} {time.time() - t0:.0f}s\n")


def flat(x, pre=''):
    """All numbers of a nested JSON structure, keyed by path."""
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            if k not in ('seconds', 'dataset'):
                out.update(flat(v, f'{pre}/{k}'))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out.update(flat(v, f'{pre}[{i}]'))
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out[pre] = float(x)
    return out


def maxdiff(a, b):
    fa, fb = flat(a), flat(b)
    assert set(fa) == set(fb), (set(fa) ^ set(fb))
    keys = [k for k in fa if not k.endswith('/seconds')]
    d = {k: abs(fa[k] - fb[k]) for k in keys}
    worst = max(d, key=d.get)
    return d[worst], worst, len(keys)


def compare(pairs):
    rows = []
    for lab, new, old in pairs:
        a, b = json.load(open(new)), json.load(open(old))
        m, where, n = maxdiff(a, b)
        rows.append(dict(check=lab, numbers=n, max_abs_diff=m, at=where))
    return pd.DataFrame(rows)


def repro_checks():
    pairs = []
    for d in REPRO:
        pairs.append((f'stability {d} vs results/exp4/stability', OUT + f'repro/stability/{d}.json', f'results/exp4/stability/{d}.json'))
        pairs.append((f'readouts {d} vs results/exp4/readouts', OUT + f'repro/readouts/{d}.json', f'results/exp4/readouts/{d}.json'))
    return compare(pairs)


def phase2_checks():
    rows = []
    for d in ADDED:
        a = json.load(open(OUT + f'readouts/{d}.json'))['reloc_on']
        b = json.load(open(f'results/exp4/readouts_phase2/{d}.json'))['reloc_on']
        m, where, n = maxdiff(a, b)
        rows.append(dict(check=f'readouts {d} relocation on vs results/exp4/readouts_phase2', numbers=n, max_abs_diff=m, at=where))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- report
def stability_G():
    rows = []
    for d in ALL:
        src = 'results/exp4/stability/' if d in MAIN else OUT + 'stability/'
        J = json.load(open(src + f'{d}.json'))
        for pp, rr in J['p'].items():
            for r in rr:
                rows.append(dict(dataset=d, p=float(pp), **r))
    G = pd.DataFrame(rows).groupby(['p', 'k', 'dataset']).mean(numeric_only=True).reset_index()
    G['b_minus_a'] = G.corrected - G.plain
    for c in ['plain', 'corrected', 'correction_only']:
        G[f'log_{c}'] = np.log(G[c] / G['pop'])
    G['group'] = np.where(G.dataset.isin(MAIN), 'main', 'added')
    return G


def readout_values():
    rows = []
    for d in ALL:
        J = json.load(open(('results/exp4/readouts/' if d in MAIN else OUT + 'readouts/') + f'{d}.json'))
        for reloc in ['reloc_off', 'reloc_on']:
            dr = J[reloc]['draws']
            for Rm in ['R1', 'R1mic', 'R2', 'R3', 'R4']:
                if Rm == 'R4' and reloc == 'reloc_off':
                    continue
                for corr in ['corrected', 'plain']:
                    x = np.array([v[corr][Rm] for v in dr]); p = np.array([v['pop'][Rm] for v in dr])
                    with np.errstate(divide='ignore'):
                        lg = np.log(x / p)
                    rows.append(dict(dataset=d, group='main' if d in MAIN else 'added', relocation=reloc.split('_')[1],
                                     measure=Rm, reconstruction=corr, raw=x.mean(), log_ratio=lg.mean(),
                                     n_zero_draws=int((x == 0).sum()), n_zero_pop_draws=int((p == 0).sum())))
    return pd.DataFrame(rows)


SETS = [('20 main', MAIN), ('10 added', ADDED), ('30', ALL)]


def cell(X, c, t):
    r = A.corr(X, c, t)[0]
    return f"{r['rho']:+.3f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + ('*' if r['lo'] > 0 or r['hi'] < 0 else '')


def report():
    fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
    tgt = fu[A.PRIMARY]
    print('# Experiment 8 (exploratory): p-sweep and alternative ranking readouts on 30 datasets\n')
    print('Design: EXP8_DESIGN.md (acf98c4). Target: log(best / most-popular NDCG@10), best = validation-selected of 15 '
          '(dataset_table_followup.csv). Spearman [bootstrap 95% CI over datasets, 2,000 resamples, seed 0, the same '
          'resamples for every score within a set]; * = CI excludes 0.\n')
    print('## Checks\n')
    C = pd.concat([repro_checks(), phase2_checks()], ignore_index=True)
    print(C.to_markdown(index=False, floatfmt='.1e'))
    G = stability_G()
    old = pd.read_csv('results/exp4/stability_psweep.csv')
    mg = old.merge(G, on=['p', 'k', 'dataset'], suffixes=('_old', ''))
    dev = max((mg[f'{c}_old'] - mg[c]).abs().max() for c in ['plain', 'corrected', 'correction_only', 'pop', 'c_mean', 'c_top5'])
    print(f'\nstability_psweep.csv (20 main) rebuilt from the stored JSON: {len(mg)} rows, max |diff| {dev:.1e}.')
    # reproduce stability_psweep_correlations.md (20 main)
    md = open('results/exp4/stability_psweep_correlations.md').read().splitlines()
    rec = []
    for line in md:
        f = [x.strip() for x in line.strip('|').split('|')]
        if len(f) == 6 and f[0].replace('.', '').isdigit():
            for c, s in zip(['log_plain', 'log_corrected', 'log_correction_only'], f[2:5]):
                X = G[(G.p == float(f[0])) & (G.k == int(f[1])) & G.dataset.isin(MAIN)].set_index('dataset').join(tgt)
                r = A.corr(X, c, A.PRIMARY)[0]
                rho, lo, hi = [float(t) for t in s.replace('[', ' ').replace(']', ' ').replace(',', ' ').replace('*', ' ').split()]
                rec.append(max(abs(rho - r['rho']), abs(lo - r['lo']), abs(hi - r['hi'])))
    print(f'stability_psweep_correlations.md recomputed: {len(rec)} cells (rho, lo, hi), max |diff| {max(rec):.1e} '
          '(stored values have 3 / 2 decimals).')
    V = readout_values()
    pv = pd.read_csv('results/exp4/readouts_phase1_values.csv', index_col=0)
    dv = 0.0
    for col in pv.columns:
        Rm, reloc, form = [t.strip() for t in col.split('|')]
        x = V[(V.measure == Rm) & (V.relocation == reloc.split()[1]) & (V.reconstruction == 'corrected') & V.dataset.isin(MAIN)]
        x = x.set_index('dataset')['raw' if form == 'raw' else 'log_ratio']
        dv = max(dv, (x - pv[col].loc[x.index]).abs().max())
    print(f'readouts_phase1_values.csv (20 main, corrected) rebuilt from the stored JSON: max |diff| {dv:.1e}.')
    st = pd.read_csv('results/exp4/readouts_phase1.csv').set_index('variant')
    dt = []
    for v in st.index:
        Rm, reloc, form = [t.strip() for t in v.split('|')]
        for corr, colname in [('corrected', 'S~: target'), ('plain', 'S (off): target')]:
            x = V[(V.measure == Rm) & (V.relocation == reloc.split()[1]) & (V.reconstruction == corr) & V.dataset.isin(MAIN)]
            X = x.set_index('dataset')[['raw' if form == 'raw' else 'log_ratio']].rename(columns=lambda _: 'v').join(tgt)
            r = A.corr(X, 'v', A.PRIMARY)[0]
            rho, lo, hi = [float(t) for t in st.loc[v, colname].replace('[', ' ').replace(']', ' ').replace(',', ' ').replace('*', ' ').split()]
            dt.append(max(abs(rho - r['rho']), abs(lo - r['lo']), abs(hi - r['hi'])))
    print(f'readouts_phase1.csv target columns recomputed: {len(dt)} cells, max |diff| {max(dt):.1e} (stored with 2 decimals).\n')

    print('## Table 1. Perturbation size: Spearman of log(recall / popularity recall) with the gain\n')
    rows = []
    for k in [50, 200]:
        for p in sorted(G.p.unique()):
            row = {'k': k, 'p': p}
            for sl, ds in SETS:
                X = G[(G.p == p) & (G.k == k) & G.dataset.isin(ds)].set_index('dataset').join(tgt)
                for c, lab in [('log_plain', 'uncorrected'), ('log_corrected', 'corrected'), ('log_correction_only', 'correction only')]:
                    row[f'{sl}: {lab}'] = cell(X, c, A.PRIMARY)
            rows.append(row)
    T1 = pd.DataFrame(rows)
    print(T1.to_markdown(index=False))
    T1.to_csv(OUT + 'table1_psweep_correlations.csv', index=False)
    bad = G[~np.isfinite(G[['log_plain', 'log_corrected', 'log_correction_only']]).all(axis=1)]
    print('\nNon-finite sweep scores: ' + (', '.join(f'{r.dataset} p={r.p} k={r.k}' for r in bad.itertuples()) or 'none') + '.')

    print('\n## Table 2. Mean c_j over the 5 leading directions (k = 200), against 1 / (1 - p)\n')
    rows = []
    for p in sorted(G.p.unique()):
        x = G[(G.p == p) & (G.k == 200)]
        row = {'p': p, '1/(1-p)': 1 / (1 - p)}
        for sl, ds in SETS:
            y = x[x.dataset.isin(ds)].c_top5
            row[f'{sl}: mean'] = y.mean(); row[f'{sl}: min'] = y.min(); row[f'{sl}: max'] = y.max()
        row['30: datasets above 1/(1-p)'] = f"{int((x.c_top5 > 1 / (1 - p)).sum())}/{len(x)}"
        rows.append(row)
    T2 = pd.DataFrame(rows)
    print(T2.to_markdown(index=False, floatfmt='.4f'))
    T2.to_csv(OUT + 'table2_ctop5.csv', index=False)

    print('\n## Table 3. Alternative ranking measures (k = 50, p = 0.1, 10 draws): Spearman with the gain\n')
    names = {'R1': 'recovery averaged over users (R1)', 'R1mic': 'pooled recovery (R1mic)', 'R2': 'AUC hidden vs never-observed (R2)',
             'R3': 'global top-L precision (R3)', 'R4': 'AUC hidden vs relocated (R4)'}
    for reloc in ['on', 'off']:
        rows = []
        for Rm in ['R1mic', 'R1', 'R2', 'R3', 'R4']:
            if Rm == 'R4' and reloc == 'off':
                continue
            for form in ['raw', 'log_ratio']:
                for corr in ['corrected', 'plain']:
                    row = {'measure': names[Rm], 'form': 'raw' if form == 'raw' else 'log ratio to popularity',
                           'reconstruction': 'corrected' if corr == 'corrected' else 'uncorrected'}
                    for sl, ds in SETS:
                        x = V[(V.measure == Rm) & (V.relocation == reloc) & (V.reconstruction == corr) & V.dataset.isin(ds)]
                        X = x.set_index('dataset')[[form]].join(tgt)
                        row[sl] = cell(X, form, A.PRIMARY)
                    rows.append(row)
        T3 = pd.DataFrame(rows)
        print(f'Relocation {reloc}' + (' (the paper\'s setting)' if reloc == 'on' else '') + ':\n')
        print(T3.to_markdown(index=False) + '\n')
        T3.to_csv(OUT + f'table3_readouts_reloc_{reloc}.csv', index=False)
    z = V[(V.n_zero_draws > 0) | (V.n_zero_pop_draws > 0) | ~np.isfinite(V.log_ratio)]
    print('Undefined values (a draw with zero for a measure or for its popularity reference):\n')
    print(z[['dataset', 'relocation', 'measure', 'reconstruction', 'n_zero_draws', 'n_zero_pop_draws', 'log_ratio']].to_markdown(index=False)
          if len(z) else 'none')
    G.to_csv(OUT + 'stability_psweep_30.csv', index=False)
    V.to_csv(OUT + 'readouts_values_30.csv', index=False)
    print('\nCombined files: results/exp8/stability_psweep_30.csv, results/exp8/readouts_values_30.csv.')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1]
    if cmd in ('repro', 'run'):
        procs = int(sys.argv[2])
        if cmd == 'repro':
            for sub in ('repro/stability/', 'repro/readouts/'):
                os.makedirs(OUT + sub, exist_ok=True)
            tasks = [(k, d, OUT + f'repro/{k}/') for d in REPRO for k in ('stability', 'readouts')]
        else:
            for sub in ('stability/', 'readouts/'):
                os.makedirs(OUT + sub, exist_ok=True)
            big = ['Amazon_Clothing_Shoes_and_Jewelry', 'Amazon_Electronics', 'Alibaba-iFashion', 'tmall-buy', 'gowalla']
            order = big + [d for d in ADDED if d not in big]
            tasks = [(k, d, OUT + f'{k}/') for d in order for k in ('readouts', 'stability')]
        with Pool(procs) as p:
            p.map(task, tasks, chunksize=1)
        if cmd == 'repro':
            print(repro_checks().to_markdown(index=False, floatfmt='.1e'))
    else:
        report()
