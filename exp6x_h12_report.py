"""
Experiment 6 extension, H12 on 20 / 10 / 30 (EXP6_DESIGN.md Step 4, amendment 2). No training.
  gain_100k  log(best / most-popular) NDCG@10, best = highest validation NDCG@10 among the 9 models of
             exp1_relative.BEST_SET; zero values replaced by the one-hit floor (exp1_relative); mean over samples.
             20 main: stored (results/exp1_rerun/relative/per_instance_best-of.csv), recomputed here as a check;
             10 added: results/exp6/ext30/h12/.
  gain_400k  log(best / most-popular) NDCG@10, best = highest validation NDCG@10 among the 15-model main library
             (exp1_study_analysis rule, ties by library order); mean over seeds. Recomputed from the runs and checked
             against the stored dataset table. Sensitivity (exploratory): best among the same 9 models.
  metric     Phase 2 variant (exp5): 400k = stored (exp5.stored_metric), 100k = mean over samples.
  python exp6x_h12_report.py
"""
import glob
import json
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, binomtest

sys.argv = sys.argv[:1]
import exp1_relative as R          # noqa: E402  (argparse at import: K = 10)
import exp5                         # noqa: E402

MAIN, ADDED = exp5.MAIN, exp5.ADDED
NINE = R.BEST_SET
FIFTEEN = json.load(open('results/exp1_study/analysis/model_sets.json'))['followup']
H = 'results/exp6/ext30/h12/'


def gain100(root, splits):
    met = pd.read_csv(root + 'metrics.csv').set_index('instance')
    runs = pd.DataFrame([json.load(open(f)) for f in glob.glob(root + 'runs/*.json')])
    ok = runs[(runs.status == 'success') & runs.model.isin(NINE)]
    n_ok = ok.groupby('instance').model.nunique()
    best = ok.loc[ok.groupby('instance').valid_ndcg10.idxmax()].set_index('instance')
    rows = []
    for inst in met.index:
        sp = pickle.load(open(splits + f'{inst}.pkl', 'rb'))
        _, floor = R.random_reference(sp)
        b, mp = best.loc[inst, 'ndcg'], met.loc[inst, 'mostpop_ndcg@10']
        rows.append(dict(instance=inst, dataset=met.loc[inst, 'dataset'], n_models=int(n_ok.get(inst, 0)), best_model=best.loc[inst, 'model'],
                         gain=np.log((b if b > 0 else floor['ndcg']) / (mp if mp > 0 else floor['ndcg']))))
    return pd.DataFrame(rows)


def gain400():
    it = pd.read_csv('results/exp1_study/analysis/instance_table_followup.csv')
    rows = []
    for _, r in it.iterrows():
        v = {m: json.load(open(f'results/exp1_study/runs/{r.instance}__{m}.json')) for m in FIFTEEN}
        out = dict(instance=r.instance, dataset=r.dataset)
        for lab, ms in [('15', FIFTEEN), ('9', [m for m in FIFTEEN if m in NINE])]:
            b = sorted(ms, key=lambda m: (-v[m]['valid_ndcg@10'], FIFTEEN.index(m)))[0]
            out[f'best_{lab}'] = b
            out[f'gain_{lab}'] = np.log(v[b]['test_ndcg@10'] / r['mostpop_test_ndcg@10'])
        rows.append(out)
    return pd.DataFrame(rows)


def main():
    assert len([m for m in FIFTEEN if m in NINE]) == 9
    # 100k side
    g_main = gain100('results/exp1_rerun/', 'results/exp1_rerun/splits/')
    g_main = g_main[g_main.dataset.isin(MAIN)]
    stored = pd.read_csv('results/exp1_rerun/relative/per_instance_best-of.csv').set_index('instance')['y|log(best/mostpop)|ndcg']
    chk100 = (g_main.set_index('instance').gain - stored.reindex(g_main.instance).values).abs().max()
    g_add = gain100(H, H + 'splits/')
    assert (g_add.n_models == 9).all(), g_add[g_add.n_models < 9]
    g100 = pd.concat([g_main, g_add]).groupby('dataset').gain.mean()
    # 400k side
    G = gain400()
    stored400 = pd.read_csv('results/exp1_study/analysis/dataset_table_followup.csv', index_col=0)['log_best_mp_ndcg@10']
    g400 = G.groupby('dataset')[['gain_15', 'gain_9']].mean()
    chk400 = (g400.gain_15 - stored400.loc[g400.index]).abs().max()
    # metric
    # metric(400k) as in exp5.report: mean over the 400k instances (seeds 0-2) of exp5.metric_df
    J = pd.DataFrame([json.load(open(f)) for f in glob.glob('results/exp5/metric/*.json')])
    J4 = pd.DataFrame([json.load(open(f)) for f in glob.glob(H + 'metric400/*.json')])
    m400 = pd.concat([J[J.kind == '400k'].groupby('dataset').metric.mean().loc[MAIN], J4.groupby('dataset').metric.mean().loc[ADDED]])
    m100_main = J[J.kind == '100k'].groupby('dataset').metric.mean()
    Ja = pd.DataFrame([json.load(open(f)) for f in glob.glob(H + 'metric/*.json')])
    m100 = pd.concat([m100_main.loc[MAIN], Ja.groupby('dataset').metric.mean().loc[ADDED]])
    X = pd.DataFrame({'metric_100k': m100, 'metric_400k': m400, 'gain_100k': g100, 'gain_400k_15': g400.gain_15, 'gain_400k_9': g400.gain_9})
    X['d_metric'] = X.metric_400k - X.metric_100k
    X['d_gain_15v9'] = X.gain_400k_15 - X.gain_100k
    X['d_gain_9v9'] = X.gain_400k_9 - X.gain_100k
    X['group'] = ['main' if d in MAIN else 'added' for d in X.index]
    ease = G.assign(e=G.best_15 == 'EASE').groupby('dataset').e.agg(['sum', 'size'])
    X['ease_selected_400k'] = (ease['sum'].astype(int).astype(str) + '/' + ease['size'].astype(str)).reindex(X.index)
    print('EXPERIMENT 6 EXTENSION, H12 on 20 / 10 / 30 (EXP6_DESIGN.md Step 4, amendment 2).')
    print(f'Checks: 100k gain recomputed vs stored (20 main) max |diff| {chk100:.1e}; 400k gain (15 models) recomputed vs stored '
          f'(30) max |diff| {chk400:.1e}; 100k samples of the added: {len(g_add)} instances, 9 models each.\n')
    rows = []
    for lab, ds in [('20 main', MAIN), ('10 added', ADDED), ('30 pooled', MAIN + ADDED)]:
        x = X.loc[ds]
        pos, n = int((x.d_metric > 0).sum()), int(x.d_metric.notna().sum())
        inf = int(np.isinf(x.d_metric).sum())
        fin = x.d_metric[np.isfinite(x.d_metric)]
        r15, p15 = spearmanr(x.d_metric, x.d_gain_15v9, alternative='greater')
        r9, p9 = spearmanr(x.d_metric, x.d_gain_9v9, alternative='greater')
        lo15, hi15 = exp5.boot_rho(x.d_metric, x.d_gain_15v9)
        lo9, hi9 = exp5.boot_rho(x.d_metric, x.d_gain_9v9)
        e = ease.loc[ds]
        rows.append({'set': lab, 'direction: metric(400k) > metric(100k)': f'{pos}/{n}, sign test p = {binomtest(pos, n, 0.5, alternative="greater").pvalue:.4g}',
                     'mean d_metric (finite)': f'{fin.mean():+.3f} (infinite: {inf})',
                     'Spearman 15-vs-9 (pre-specified)': f'{r15:+.3f} [{lo15:+.2f}, {hi15:+.2f}], p = {p15:.4g}',
                     'Spearman 9-vs-9 (exploratory)': f'{r9:+.3f} [{lo9:+.2f}, {hi9:+.2f}], p = {p9:.4g}',
                     'EASE selected at 400k (instances)': f"{int(e['sum'].sum())}/{int(e['size'].sum())}",
                     'mean change in 400k gain, 15 -> 9 models': f'{(x.gain_400k_9 - x.gain_400k_15).mean():+.4f} '
                                                                 f'(changed on {int((x.gain_400k_9 != x.gain_400k_15).sum())}/{len(x)} datasets)'})
    print(pd.DataFrame(rows).set_index('set').T.to_markdown())
    print('\nPer dataset:\n' + X.round(3).to_markdown())
    print('\nSelected 400k model counts (15 models): ' + str(G.best_15.value_counts().to_dict()))
    X.to_csv('results/exp6/ext30/h12_30.csv')


if __name__ == '__main__':
    main()
