"""
Experiment 6 extension (EXP6_DESIGN.md 556e988, amendments 1-2): final outputs, from stored values (no training).
  Step 3 long tail on 30 (rule (ii) failures; long-tail RPA at 50% for every rule: 11 main as reported, 8 newly included
  main exploratory, 10 added, pooled labelled; ta-feng side check), Step 5 (H11 breakdown, H13 on 9), the RPA-by-rate
  table 20/10/30, the LightGCN table, the final noise table (H3 and S_rank - SC per setting), per_dataset_30.csv,
  wall-clock cost. Writes results/exp6/ext30/final_*.md / .csv and results/exp6/per_dataset_30.csv.
  python exp6x_final.py
"""
import glob
import json
import os
import pickle
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_1samp
from sklearn.metrics import roc_auc_score

import exp5
import exp6x_report as Rp

MAIN, ADDED, OUT = Rp.MAIN, Rp.ADDED, Rp.OUT
ALL = MAIN + ADDED
SMALL12 = ['lastfm', 'RentTheRunway', 'ml-1m', 'steam', 'anime', 'yahoo-music', 'netflix', 'pinterest', 'BeerAdvocate',
           'RateBeer', 'Behance', 'GoodReads']
NEW8 = [d for d in MAIN if d not in SMALL12]
GRID = {**{r: (10, 30, 50, 70, 90) for r in ('SC_low', 'SC_high', 'Temporal', 'Random')},
        **{r: (50, 70, 90) for r in ('SVDho_low', 'Sim', 'pop_head', 'CE_low')}, **{r: (50, 70) for r in ('Srel', 'comb', 'Srank', 'pop_tail')}}
LT_RULES = ['SC_low', 'pop_head', 'SC_high', 'SVDho_low', 'Sim', 'CE_low', 'Temporal', 'Random', 'Srel', 'comb', 'Srank', 'pop_tail']
LT_PREV = {'SC_low', 'pop_head', 'CE_low', 'Random', 'Srel', 'comb', 'Srank', 'pop_tail'}      # reported earlier on the 11
LONG = []          # rows of per_dataset_30.csv


def add(ds, analysis, quantity, value):
    LONG.append(dict(dataset=ds, group='main' if ds in MAIN else 'added', analysis=analysis, quantity=quantity, value=value))


def cell(v, digits=4):
    v = pd.Series(v).dropna()
    if not len(v):
        return ''
    m, lo, hi = Rp.boot(v)
    return f'{m:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}] ({int((v > 0).sum())}/{len(v)})'


# ---------------------------------------------------------------- selection (RPA by rate)
def selection():
    full = {d: json.load(open(f'results/exp1_study/runs/{d}__b400k_s0__EASE.json'))['test_ndcg@10'] for d in ALL}
    rows = []
    for f in glob.glob('results/exp2/runs/*__B_*__EASE.json') + glob.glob(OUT + 'runs/*__B_*__EASE.json'):
        j = json.load(open(f))
        rule, q = j['condition'][2:].rsplit('_q', 1)
        rows.append(dict(dataset=j['dataset'], rule='Random' if rule.startswith('Random') else rule, q=int(q), ndcg=j['test_ndcg@10']))
    for f in glob.glob('results/exp6/runs/*.json'):
        j = json.load(open(f))
        rows.append(dict(dataset=j['dataset'], rule=j['rule'], q=int(round(float(j['q']) * 100)), ndcg=j['test_ndcg@10']))
    D = pd.DataFrame(rows)
    D = D[D.apply(lambda r: r.rule in GRID and r.q in GRID[r.rule], axis=1)]
    D = D.groupby(['dataset', 'rule', 'q']).ndcg.mean().reset_index()
    D['rpa'] = (D.ndcg - D.dataset.map(full)) / D.dataset.map(full)
    for r in D.itertuples():
        add(r.dataset, 'selection EASE', f'RPA {r.rule} q{r.q}', r.rpa)
    T = []
    for rule, qs in GRID.items():
        for q in qs:
            x = D[(D.rule == rule) & (D.q == q)].set_index('dataset').rpa
            T.append({'rule': rule, 'keep %': q, '20 main': cell(x.reindex(MAIN)), '10 added': cell(x.reindex(ADDED)), '30 pooled': cell(x.reindex(ALL))})
    T = pd.DataFrame(T)
    # LightGCN at 50%
    L = []
    fl = {d: json.load(open(f'results/exp1_study/runs/{d}__b400k_s0__LightGCN.json'))['test_ndcg@10'] for d in ALL}
    for f in glob.glob('results/exp2/runs/*__B_*_q50__LightGCN.json') + glob.glob(OUT + 'runs/*__LightGCN.json'):
        j = json.load(open(f))
        L.append(dict(dataset=j['dataset'], rule=j['condition'][2:-4], rpa=(j['test_ndcg@10'] - fl[j['dataset']]) / fl[j['dataset']]))
    L = pd.DataFrame(L).pivot(index='dataset', columns='rule', values='rpa')
    LG = []
    for lab, ds in [('20 main', MAIN), ('10 added', ADDED), ('30 pooled', ALL)]:
        x = L.reindex(ds)
        LG.append({'set': lab, 'SC_low': cell(x.SC_low), 'Random_s0': cell(x.Random_s0), 'SC_low - Random_s0': cell(x.SC_low - x.Random_s0)})
        if lab != '30 pooled':
            for d in ds:
                add(d, 'selection LightGCN q50', 'RPA SC_low - Random_s0', x.loc[d, 'SC_low'] - x.loc[d, 'Random_s0'])
    return T, pd.DataFrame(LG)


# ---------------------------------------------------------------- long tail (Step 3)
def lt_value(ds, rule):
    q = 'None' if rule == 'full' else '0.5'
    names = [f'Random_s{s}' for s in range(3)] if rule == 'Random' else [rule]
    vals = []
    for n in names:
        for root in (OUT + 'longtail/', 'results/exp6/longtail/'):
            p = root + f'{ds}__{n}_q{q}.json'
            if os.path.exists(p):
                vals.append(json.load(open(p)))
                break
    if len(vals) < len(names):
        return None
    return {k: float(np.mean([v[k] for v in vals])) for k in ('ndcg_longtail', 'ndcg_all')}


def longtail():
    full = {d: lt_value(d, 'full') for d in ALL}
    missing = [d for d in ALL if full[d] is None]
    assert not missing, missing
    ok = [d for d in ALL if full[d]['ndcg_longtail'] > 0]
    fail = [d for d in ALL if d not in ok]
    rows, absr = [], []
    for d in ALL:
        for r in LT_RULES:
            v = lt_value(d, r)
            if v is None:
                continue
            f = full[d]['ndcg_longtail']
            rows.append(dict(dataset=d, rule=r, rpa=(v['ndcg_longtail'] - f) / f if f > 0 else np.nan, abs=v['ndcg_longtail'] - f))
    D = pd.DataFrame(rows)
    for r in D.itertuples():
        add(r.dataset, 'long tail q50', f'RPA {r.rule}', r.rpa)
        add(r.dataset, 'long tail q50', f'abs diff {r.rule}', r.abs)
    W = D.pivot(index='dataset', columns='rule', values='rpa')
    A_ = D.pivot(index='dataset', columns='rule', values='abs')
    # the 11 in the order of the earlier report (exp6_report2: glob order of the stored full-data files), so the bootstrap
    # reproduces the reported intervals; the bootstrap resamples by position
    prev = [json.load(open(f))['dataset'] for f in glob.glob('results/exp6/longtail/*__full_qNone.json')]
    groups = [('11 main (as reported; rules marked * new, exploratory)', [d for d in prev if d in ok and d in SMALL12]),
              ('8 main newly included (exploratory)', sorted(d for d in NEW8 if d in ok)),
              ('10 added', [d for d in ADDED if d in ok]), ('pooled (all passing rule ii)', ok)]
    T = []
    for r in LT_RULES:
        row = {'rule': r + ('' if r in LT_PREV else ' *')}
        for lab, ds in groups:
            row[lab.split(' (')[0]] = cell(W[r].reindex(ds))
        T.append(row)
    T.append({'rule': 'SC_low - pop_head', **{lab.split(' (')[0]: cell((W.SC_low - W.pop_head).reindex(ds)) for lab, ds in groups}})
    TA = [{'rule': 'SC_low - pop_head (absolute NDCG@10)', **{lab.split(' (')[0]: cell((A_.SC_low - A_.pop_head).reindex(ds), 5)
                                                               for lab, ds in groups}}]
    fails = pd.DataFrame([dict(dataset=d, group='main' if d in MAIN else 'added', full_longtail_ndcg=full[d]['ndcg_longtail'])
                          for d in fail])
    side = pd.DataFrame({r: lt_value('ta-feng', r) for r in ['Random_s0', 'Random_s1', 'Random_s2', 'SC_low']}).T
    return pd.DataFrame(T), pd.DataFrame(TA), fails, groups, side, full


# ---------------------------------------------------------------- noise table (final)
def noise():
    Aa, Am = Rp.auc_added(), Rp.auc_main()
    A_ = pd.concat([Am, Aa])
    A_ = A_[A_.condition.isin(Rp.CONDS)]
    w = A_.pivot_table(index=['dataset', 'condition'], columns='score', values='auc')
    sc = w['SC'].unstack('condition')[Rp.CONDS]
    d = (w['S_rank (corrected)'] - w['SC']).unstack('condition')[Rp.CONDS]
    d['mean of 4'] = d[Rp.CONDS].mean(axis=1)
    for ds in ALL:
        for c in Rp.CONDS:
            add(ds, 'noise detection', f'AUC SC {c}', sc.loc[ds, c])
            add(ds, 'noise detection', f'AUC S_rank - SC {c}', d.loc[ds, c])
        add(ds, 'noise detection', 'H14: AUC S_rank - SC mean of 4', d.loc[ds, 'mean of 4'])
    rows = []
    for c in Rp.CONDS + ['mean of 4']:
        row = {'setting': c}
        for lab, ds in [('20 main', MAIN), ('10 added', ADDED), ('30 pooled', ALL)]:
            if c != 'mean of 4':
                m, lo, hi = Rp.boot(sc.loc[ds, c])
                row[f'H3: mean AUC(SC), {lab}'] = f'{m:.4f} [{lo:.4f}, {hi:.4f}]'
            row[f'S_rank - SC, {lab}'] = cell(d.loc[ds, c])
        rows.append(row)
    neg = d[(d[Rp.CONDS] < 0).any(axis=1)]
    neg = neg.assign(group=['main' if x in MAIN else 'added' for x in neg.index])
    return pd.DataFrame(rows), neg


# ---------------------------------------------------------------- H11 breakdown, H13 on 9
def h11():
    txt = open('results/exp5/report.md').read()
    block = txt.split('Per dataset:')[1].split('H12')[0]
    rows = [l.split('|')[1:5] for l in block.splitlines() if l.startswith('|') and not l.startswith('|:') and 'dataset' not in l]
    H = pd.DataFrame([[a.strip(), float(b), float(c), float(e)] for a, b, c, e in rows], columns=['dataset', 'metric', 'spread', 'n_beat']).set_index('dataset')
    assert len(H) == 30
    out = []
    for lab, ds in [('20 main', MAIN), ('10 added', ADDED), ('30 (pre-specified, as reported)', ALL)]:
        x = H.loc[ds]
        row = {'set': lab}
        for y in ('spread', 'n_beat'):
            r, p = spearmanr(x.metric, x[y], alternative='greater')
            lo, hi = exp5.boot_rho(x.metric, x[y])
            row[y] = f'{r:+.3f} [{lo:+.2f}, {hi:+.2f}], p = {p:.3g}'
        out.append(row)
    for d in ALL:
        add(d, 'H11', 'n_beat', H.loc[d, 'n_beat']); add(d, 'H11', 'spread', H.loc[d, 'spread']); add(d, 'H11/H12', 'metric (stored seed 0)', H.loc[d, 'metric'])
    return pd.DataFrame(out)


def h13():
    main = pd.read_csv('results/exp5/H13.csv', index_col=0)
    rows, excl = [], []
    for d in ADDED:
        tr = pickle.load(open(f'results/exp1_study/splits/{d}__b400k_s0.pkl', 'rb'))['train'].reset_index(drop=True)
        u = sorted(pd.to_numeric(tr.rating, errors='coerce').unique())
        if len(u) <= 1:
            excl.append((d, 'no ratings in the training file')); continue
        if not set(u) <= {1, 2, 3, 4, 5}:
            excl.append((d, f'scale {min(u):g}-{max(u):g}')); continue
        S = pickle.load(open(OUT + f'scores/{d}__clean.pkl', 'rb'))
        assert S['n'] == len(tr)
        y = (pd.to_numeric(tr.rating) < 3).astype(int).values
        rows.append(dict(dataset=d, share_noise=y.mean(), **{s: roc_auc_score(y, S['scores'][s].values)
                                                             for s in ['SC', 'SVD_heldout', 'SVD_insample', 'CE_loss', 'Sim', 'popularity']}))
    Ad = pd.DataFrame(rows).set_index('dataset')
    out = []
    for lab, x in [('7 main (as reported)', main.SC), ('2 added', Ad.SC), ('9 pooled', pd.concat([main.SC, Ad.SC]))]:
        m, lo, hi = Rp.boot(x)
        p = ttest_1samp(x - 0.5, 0, alternative='greater').pvalue if len(x) > 2 else np.nan
        out.append({'set': lab, 'n': len(x), 'mean AUC(SC) [bootstrap CI]': f'{m:.4f} [{lo:.4f}, {hi:.4f}]', 'CI above 0.5': lo > 0.5,
                    'one-sided t p': p, 'AUC > 0.5': f'{int((x > 0.5).sum())}/{len(x)}'})
    for d, r in pd.concat([main, Ad]).iterrows():
        add(d, 'H13', 'AUC SC (rating < 3)', r.SC)
    return pd.DataFrame(out), Ad, excl


# ---------------------------------------------------------------- wall clock
def wallclock():
    tl = [l.split() for l in open(OUT + 'train.log') if 'rc=' in l]
    secs = pd.DataFrame([dict(kind=l[1].rstrip('0123456789'), s=int(l[-1].rstrip('s'))) for l in tl])
    sc = pd.DataFrame([pickle.load(open(f, 'rb'))['total_seconds'] for f in glob.glob(OUT + 'scores/*.pkl')], columns=['s'])
    h = pd.DataFrame([json.load(open(f)) for f in glob.glob(OUT + 'h12/runs/*.json')])
    mt = lambda pat: [os.path.getmtime(f) for f in glob.glob(pat)]
    fmt = lambda t: time.strftime('%Y-%m-%d %H:%M', time.localtime(t))
    lt = mt(OUT + 'longtail/*.json')
    rows = [dict(step='Step 2 scores (50 conditions)', process_hours=sc.s.sum() / 3600, wall='2026-12-16 12:19 - ' + fmt(max(mt(OUT + 'scores/*.pkl')))),
            dict(step='Step 2 training, GPU (290 runs)', process_hours=secs[secs.kind == 'gpu'].s.sum() / 3600, wall=''),
            dict(step='Step 2 training, CPU EASE (270 runs + 17 failed attempts)', process_hours=secs[secs.kind == 'cpu'].s.sum() / 3600,
                 wall='2026-12-16 12:49 - ' + fmt(max(mt(OUT + 'runs/*.json')))),
            dict(step='Step 4 H12 models on 100k samples (270 runs)', process_hours=h.seconds.sum() / 3600,
                 wall='2026-12-16 14:52 - ' + fmt(max(mt(OUT + 'h12/metric/*.json')))),
            dict(step='Step 4 metric on 400k instances (24)', process_hours=np.nan, wall=fmt(min(mt(OUT + 'h12/metric400/*.json'))) + ' - ' + fmt(max(mt(OUT + 'h12/metric400/*.json')))),
            dict(step='Step 3 long tail (310 evaluations)', process_hours=np.nan, wall=fmt(min(lt)) + ' - ' + fmt(max(lt)))]
    return pd.DataFrame(rows)


def main():
    T_sel, T_lgcn = selection()
    T_lt, T_lta, fails, groups, side, full = longtail()
    T_noise, neg = noise()
    T_h11 = h11()
    T_h13, Ad13, excl13 = h13()
    H56 = Rp.h56_diffs()
    for lab in ('main', 'added'):
        for d, r in H56[lab].iterrows():
            add(d, 'H5', 'NDCG@10 SC removal - random removal', r.H5); add(d, 'H6', 'RPA SC_low - Random q50', r.H6)
    h15 = pd.read_csv(OUT + 'h15_added.csv', index_col=0)
    for d, r in h15.iterrows():
        add(d, 'H15', 'long-tail RPA SC_low - pop_head q50', r.rpa_diff); add(d, 'H15', 'long-tail abs SC_low - pop_head q50', r.abs_diff)
    h12 = pd.read_csv(OUT + 'h12_30.csv', index_col=0)
    for d, r in h12.iterrows():
        for c in ['metric_100k', 'metric_400k', 'gain_100k', 'gain_400k_15', 'gain_400k_9', 'd_metric', 'd_gain_15v9', 'd_gain_9v9']:
            add(d, 'H12', c, r[c])
    for d in ALL:
        add(d, 'long tail', 'full-data long-tail NDCG@10', full[d]['ndcg_longtail'])
    P = pd.DataFrame(LONG)
    P.to_csv('results/exp6/per_dataset_30.csv', index=False)
    W = wallclock()
    T_sel.to_csv(OUT + 'final_rpa_by_rate.csv', index=False); T_lt.to_csv(OUT + 'final_longtail.csv', index=False)
    T_noise.to_csv(OUT + 'final_noise.csv', index=False)
    with open(OUT + 'final_tables.md', 'w') as f:
        w = lambda s='': f.write(s + '\n')
        w('## Noise detection (final table)\n\nH3 = mean AUC of SC [bootstrap 95% CI]; S_rank (corrected) - SC AUC per setting and mean of the four '
          '(= H14 statistic): mean [CI] (datasets positive / n).\n')
        w(T_noise.to_markdown(index=False)); w()
        w(f'Datasets with S_rank - SC < 0 in at least one setting ({len(neg)}):\n'); w(neg.round(4).to_markdown()); w()
        w('Full AUC table for every score and setting: results/exp6/ext30/table_noise_auc.csv (report_early.md).\n')
        w('## Selection, EASE: RPA by rule and rate (main grid), mean [CI] (datasets positive / n); 30 = pooled\n')
        w(T_sel.to_markdown(index=False)); w()
        w('## Selection, LightGCN at 50%: RPA\n'); w(T_lgcn.to_markdown(index=False)); w()
        w('## Long tail (Step 3, cap lifted), 50% kept: long-tail RPA, mean [CI] (datasets positive / n)\n')
        w('Groups: ' + '; '.join(f'{lab}: {len(ds)}' for lab, ds in groups) + '. Rules marked * were not in the earlier long-tail report '
          '(new on the 11 as well, exploratory). Pooled = all datasets passing rule (ii), labelled pooled.\n')
        w('Rule (ii) failures (full-data long-tail NDCG@10 = 0): ' + (fails.to_markdown(index=False) if len(fails) else 'none') + '\n')
        w(T_lt.to_markdown(index=False)); w(); w(T_lta.to_markdown(index=False)); w()
        w('Side check, ta-feng (own EASE evaluation, unrounded; not RecBole): overall and long-tail NDCG@10 at 50%\n')
        w(side.to_markdown(floatfmt='.6f')); w()
        w('## H11 breakdown (pre-specified on 30, as reported in Experiment 5; 20 and 10 descriptive)\n'); w(T_h11.to_markdown(index=False)); w()
        w('## H13 on the datasets with 1-5 ratings (same rule; 7 main as reported, 2 added)\n'); w(T_h13.to_markdown(index=False, floatfmt='.4f'))
        w('\nAdded datasets, AUC per score:\n'); w(Ad13.round(4).to_markdown())
        w('\nExcluded added datasets: ' + '; '.join(f'{d} ({r})' for d, r in excl13) + '\n')
        w('## Wall-clock cost\n'); w(W.to_markdown(index=False, floatfmt='.1f'))
    print(open(OUT + 'final_tables.md').read())


if __name__ == '__main__':
    main()
