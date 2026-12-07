"""
Experiment 2, Part A analysis (EXP2_DESIGN.md): noise detection.
Per dataset, condition and score: AUC (injected vs genuine; higher score = more likely noise) and
precision among the top r fraction (global, ties broken at random with seed 0). Primary: r = 0.2,
popularity-proportional noise (pop_r20).
  H3: mean AUC of SC over the 20 datasets, bootstrap 95% CI (2,000 resamples over datasets, seed 0);
      supported if the CI lies above 0.5.
  H4: mean paired difference AUC(SC) - AUC(SVD-heldout), bootstrap 95% CI; supported if above 0.
  Holm over H3 and H4 on two-sided p-values (one-sample t test of AUC - 0.5; paired t test of the
  differences); support is decided by the CIs as pre-specified.
Secondary: SC against every other score (paired differences with CI), r = 0.1 and 0.3, uniform noise,
per-dataset table of all AUCs, precision among the top r, time per score, alignment checks.
Also the Step 3 training-time estimate: python exp2_partA_analysis.py estimate
"""
import glob
import json
import pickle
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

import exp2_scores as X

OUT = X.OUT
B = 2000


def boot_mean(v):
    v = np.asarray(v, float)
    idx = np.random.RandomState(0).randint(0, len(v), size=(B, len(v)))
    m = v[idx].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def prec_top(score, label, r):
    n = int(round(r * len(score)))
    tie = np.random.RandomState(0).rand(len(score))
    top = np.lexsort((tie, -score))[:n]
    return label[top].mean()


def holm(ps):
    o = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0
    for rk, i in enumerate(o):
        run = max(run, min(1, (len(ps) - rk) * ps[i]))
        adj[i] = run
    return adj


def load_all():
    rows, checks, secs = [], [], []
    for f in sorted(glob.glob(OUT + 'scores/*.pkl')):
        r = pickle.load(open(f, 'rb'))
        checks.append(dict(dataset=r['dataset'], condition=r['condition'], **{k: v for k, v in r['checks'].items()
                                                                               if k != 'score_columns_seen'},
                           score_columns_seen=','.join(r['checks']['score_columns_seen'])))
        secs.append(dict(dataset=r['dataset'], condition=r['condition'], n=r['n'], **r['seconds']))
        if r['condition'] == 'clean':
            continue
        lab = r['label'].to_numpy()
        for s in X.SCORES:
            sc = r['scores'][s].to_numpy()
            rows.append(dict(dataset=r['dataset'], condition=r['condition'], score=s, auc=roc_auc_score(lab, sc),
                             prec_top_r=prec_top(sc, lab, r['r'])))
    return pd.DataFrame(rows), pd.DataFrame(checks), pd.DataFrame(secs)


def analyse():
    res, checks, secs = load_all()
    res.to_csv(OUT + 'partA_auc.csv', index=False)
    n_jobs = len(checks)
    print(f'EXPERIMENT 2, PART A (pre-specified). {n_jobs} scoring jobs.\n')
    # alignment checks
    noisy = checks[checks.condition != 'clean']
    print('Alignment checks (all jobs): users unchanged', checks.users_unchanged.all(), '| rows unchanged',
          checks.rows_unchanged.all(), '| no duplicate pairs', checks.no_duplicate_pairs.all(),
          '| injected items not in the user\'s validation/test', checks.injected_not_in_valid_test.all(),
          '| labels seen by any score', checks.labels_seen_by_scores.any(), '| columns seen:',
          set(checks.score_columns_seen))
    print('Injected share per condition:', noisy.groupby('condition').injected_share.agg(['min', 'max']).round(4).to_dict('index'), '\n')
    p = res[res.condition == 'pop_r20'].pivot(index='dataset', columns='score', values='auc')[X.SCORES]
    assert len(p) == 20, len(p)
    # H3, H4
    m3, l3, h3 = boot_mean(p.SC)
    d4 = p.SC - p.SVD_heldout
    m4, l4, h4 = boot_mean(d4)
    p3 = stats.ttest_1samp(p.SC - 0.5, 0).pvalue
    p4 = stats.ttest_1samp(d4, 0).pvalue
    ph = holm(np.array([p3, p4]))
    prim = pd.DataFrame([
        dict(hypothesis='H3: SC detects noise (mean AUC > 0.5)', estimate=m3, ci_lo=l3, ci_hi=h3, p=p3, p_holm=ph[0],
             supported=l3 > 0.5, datasets_above=int((p.SC > 0.5).sum())),
        dict(hypothesis='H4: SC beats SVD-heldout (mean AUC difference > 0)', estimate=m4, ci_lo=l4, ci_hi=h4, p=p4,
             p_holm=ph[1], supported=l4 > 0, datasets_above=int((d4 > 0).sum()))])
    prim.to_csv(OUT + 'partA_primary.csv', index=False)
    print('PRIMARY (r = 0.2, popularity-proportional noise, 20 datasets)\n')
    print(prim.to_markdown(index=False, floatfmt='.4f'))
    # per-dataset table
    print('\nPer-dataset AUC, r = 0.2 popularity noise\n')
    print(p.to_markdown(floatfmt='.3f'))
    # secondary: SC vs every other score, all conditions
    sec = []
    for cond in ['pop_r20', 'pop_r10', 'pop_r30', 'uni_r20']:
        q = res[res.condition == cond].pivot(index='dataset', columns='score', values='auc')
        for s in X.SCORES:
            m, lo, hi = boot_mean(q[s])
            row = dict(condition=cond, score=s, mean_auc=m, auc_ci_lo=lo, auc_ci_hi=hi)
            if s != 'SC':
                dm, dl, dh = boot_mean(q.SC - q[s])
                row.update(SC_minus_score=dm, diff_ci_lo=dl, diff_ci_hi=dh, SC_better_in=int((q.SC > q[s]).sum()))
            sec.append(row)
    sec = pd.DataFrame(sec)
    sec.to_csv(OUT + 'partA_secondary.csv', index=False)
    print('\nSECONDARY: mean AUC per score and SC minus each score (paired), bootstrap 95% CI\n')
    print(sec.to_markdown(index=False, floatfmt='.3f'))
    pr = res.groupby(['condition', 'score']).prec_top_r.mean().unstack('score')[X.SCORES]
    print('\nPrecision among the top r fraction (mean over datasets; chance = r)\n')
    print(pr.to_markdown(floatfmt='.3f'))
    cols = [c for c in secs.columns if c not in ('dataset', 'condition', 'n')]
    print('\nSeconds per score and dataset (mean over the 5 conditions; median and max over datasets)\n')
    t = secs.groupby('dataset')[cols].mean()
    print(pd.DataFrame({'median_s': t.median(), 'max_s': t.max(), 'max_dataset': t.idxmax()}).to_markdown(floatfmt='.1f'))
    print(f"\nTotal CPU time of the scoring: {secs[cols].sum().sum() / 3600:.1f} h")


def estimate():
    """Step 3: training-time estimate from the main-study runs of the seed-0 instances."""
    runs = {}
    for f in glob.glob('results/exp1_study/runs/*__b400k_s0__EASE.json') + glob.glob('results/exp1_study/runs/*__b400k_s0__LightGCN.json'):
        j = json.load(open(f))
        runs[(j['instance'].split('__')[0], j['model'])] = j['seconds']
    ds = X.DATASETS
    ts = {d: 'timestamp' in pickle.load(open(f'results/exp1_study/splits/{d}__b400k_s0.pkl', 'rb'))['train'] for d in ds}
    # EASE: main-study time covers 3 fits + 3 validation evaluations + the test evaluation; one fit here
    ease_main = pd.Series({d: runs[(d, 'EASE')] for d in ds})
    ease_one = ease_main * 0.45
    n_ease_A = 7 + 2          # noisy, SC, SVD-heldout, Sim, CE, random x3 = 8; + noisy is shared -> 8 (clean reused)
    n_ease_A = 8
    n_ease_B = {d: 3 * (9 + (1 if ts[d] else 0)) for d in ds}   # 3 rates x (SC-Low, SC-High, SVD-ho, Sim, pop head, CE, Random x3, Temporal)
    lg = pd.Series({d: runs[(d, 'LightGCN')] for d in ds})
    n_lg = 4 + 4               # A: noisy, SC, SVD-heldout, random; B at 50%: SC-Low, SVD-heldout, Sim, Random
    ease_h = sum(ease_one[d] * (n_ease_A + n_ease_B[d]) for d in ds) / 3600
    lg_h = (lg * n_lg).sum() / 3600
    print('STEP 3 ESTIMATE (no training started)\n')
    print(f'EASE runs: Part A {n_ease_A * 20}, Part B {sum(n_ease_B.values())} (Temporal only on the {sum(ts.values())} datasets '
          f'with timestamps); total {n_ease_A * 20 + sum(n_ease_B.values())}')
    print(f'  per-run time = 0.45 x main-study EASE time of the seed-0 instance (one fit instead of three): median '
          f'{ease_one.median():.0f}s, max {ease_one.max():.0f}s ({ease_one.idxmax()})')
    print(f'  total {ease_h:.1f} CPU-run-hours; EASE uses all cores for the item x item inverse, so runs are serial: '
          f'about {ease_h:.0f} h wall, more under the current CPU load')
    print(f'LightGCN runs: {n_lg * 20}; per-run time = main-study time of the seed-0 instance (median {lg.median():.0f}s, '
          f'max {lg.max():.0f}s); total {lg_h:.1f} GPU-hours, about {lg_h / 2:.1f} h on 2 GPUs')
    print('Clean full-data results of the main study are reused (no run).')


if __name__ == '__main__':
    {'analyse': analyse, 'estimate': estimate}[sys.argv[1] if len(sys.argv) > 1 else 'analyse']()
