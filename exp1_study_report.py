"""Experiment 1 study, step 4: writes the report (markdown) from the analysis outputs.
Usage: python exp1_study_report.py [main|extended]"""
import json
import sys

import pandas as pd

import exp1_study as S

which = sys.argv[1] if len(sys.argv) > 1 else 'main'
A = S.OUT + 'analysis/'
f3 = lambda v: f'{v:+.3f}' if isinstance(v, float) else v


def md(df, floatfmt='{:.3f}'):
    df = df.copy()
    for c in df:
        if df[c].dtype.kind == 'f':
            df[c] = df[c].map(lambda v: '' if pd.isna(v) else floatfmt.format(v))
    return df.to_markdown(index=False)


sizes = pd.read_csv(S.OUT + 'sizes.csv').set_index('dataset')
inst = pd.read_csv(S.OUT + 'instances.csv')
ex = inst[(inst.arm == 'study') & inst.excluded].groupby('dataset')[['rows', 'users', 'items']].first()
ds = pd.read_csv(A + f'dataset_table_{which}.csv', index_col=0)
sets = json.load(open(A + 'model_sets.json'))
prim = pd.read_csv(A + f'primary_{which}.csv')
full = pd.read_csv(A + f'correlations_full_{which}.csv')
sec = pd.read_csv(A + f'secondary_{which}.csv')
dif = pd.read_csv(A + f'rho_differences_{which}.csv')
et = pd.read_csv(A + f'epochs_time_{which}.csv', index_col=0)
it = pd.read_csv(A + f'instance_table_{which}.csv')
L = []
L.append(f'# Experiment 1 study, Step 4 report ({"20 main datasets" if which == "main" else "27 datasets"})\n')
L.append('Pre-specified design: EXP1_DESIGN.md; deviations: EXP1_DEVIATIONS.md. Arm 1 results are not used.\n')
L.append('## 1. Exclusions and final datasets\n')
e = sizes.loc[ex.index, ['raw_rows_dedup', 'core_rows', 'core_users', 'core_items']].join(ex)
e['reason'] = ['5-core empty' if r.core_rows == 0 else f'{int(r["items"])} items < 500' for _, r in e.iterrows()]
L.append(md(e.reset_index()))
L.append(f'\nFinal: {len(ds)} datasets, {len(it)} instances ({int((ds.seeds == 1).sum())} used in full, 1 seed; '
         f'{int((ds.seeds == 3).sum())} with 3 seeds): {", ".join(ds.index)}.\n')
L.append('## 2. Models\n')
fam = pd.DataFrame([dict(family=S.FAMILY[m], model=m) for m in sets[which]]).groupby('family', sort=False).model.agg(', '.join)
L.append(f'Best-of set ({len(sets[which])} models that complete on every instance):\n')
L.append(md(fam.reset_index()))
L.append('\nDropped at the timing run (three original instances): ConvNCF, NNCF (GPU out of memory on all three), '
         'FISM (out of memory, GoodReads), MacridVAE (out of memory, DianPing), GCMC (over 45 min, DianPing), DGCF '
         '(over 45 min, GoodReads and DianPing).\n')
for m, v in sets[which + '_failed'].items():
    L.append(f'Failed in the full run: {m} on {len(v)} instances ({", ".join(v)}), GPU out of memory; excluded from best-of.\n')
L.append(f'Best-of model chosen per instance: {it.best_model.value_counts().to_dict()}. Families covered by the best-of '
         'set: all six. No ties at the top of validation NDCG@10.\n')
L.append('## 3. Per dataset (sorted by the primary target)\n')
t = ds[['best_models', 'best_test_ndcg@10', 'mostpop_test_ndcg@10', 'random_test_ndcg@10', 'log_best_mp_ndcg@10',
        'sc_rmse_norm_binary', 'd_spec_binary', 'seeds']].sort_values('log_best_mp_ndcg@10', ascending=False)
t.columns = ['best model (per seed)', 'best NDCG@10', 'most-popular NDCG@10', 'random NDCG@10',
             'target log(best/MP)', 'RMSE_SC norm', 'd_spec', 'seeds']
L.append(md(t.reset_index(), '{:.4g}'))
L.append('\nNDCG values are means over seeds; the target is the mean over seeds of the log ratio. Model metrics are '
         'stored by RecBole with 4 decimals; the references are exact.\n')
L.append('## 4. Primary tests (H1, H2)\n')
L.append(md(prim))
L.append('\nSpearman across datasets, bootstrap 95% percentile CI over datasets (2,000 resamples), Holm over the two '
         'two-sided p. Partial: Spearman controlling for sparsity and mean interactions per user; "adds_value" = '
         'partial CI excludes 0 in the predicted direction.\n')
L.append('## 5. Full correlation table (primary target)\n')
L.append(md(full))
L.append('\n## 6. Secondary analyses (exploratory)\n')
L.append(md(sec))
L.append('\n|rho| differences, ours minus baseline (primary target, paired bootstrap):\n')
L.append(md(dif))
L.append('\n## 7. Stopping epochs and time per model\n')
L.append(md(et.reset_index().rename(columns={'index': 'model'}), '{:.2f}'))
L.append(f'\n## 8. Figure 1\n\n![Figure 1](analysis/figure1_{which}.png)\n\nPDF: analysis/figure1_{which}.pdf\n')
open(S.OUT + f'STEP4_REPORT_{which}.md', 'w').write('\n'.join(L))
print('\n'.join(L))
