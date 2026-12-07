"""
Experiment 1 study, step 4.1: alignment check on 5 random main-run instances (seed 2026).
For each instance, independently of the analysis pipeline:
  sizes        split file (train/valid/test rows, users, catalog) == instances.csv == every run JSON
  predictor    normalised RMSE_SC (binary) recomputed from the split's training matrix == instances.csv
  most-popular NDCG@10 (test) recomputed from the split file == instances.csv
  best-of      NDCG@10 (test) read from the run JSONs (model with the highest validation NDCG@10 among the
               analysis-set models) == the value in the analysis table (dataset_table input)
Any difference stops the analysis (exit code 1).
"""
import glob
import json
import pickle
import sys

import numpy as np
import pandas as pd

import exp1_study as S
import exp1_study_queue as Q

OUT = S.OUT


def main(which='main'):
    inst = pd.read_csv(OUT + 'instances.csv').set_index('instance')
    import exp1_study_analysis as AN
    main_insts = AN.set_instances(which)
    pick = list(np.random.RandomState(2026).choice(main_insts, 5, replace=False))
    an = pd.read_csv(OUT + f'analysis/instance_table_{which}.csv').set_index('instance')
    models = json.load(open(OUT + 'analysis/model_sets.json'))[which]
    bad = []
    for i in pick:
        r = inst.loc[i]
        sp = pickle.load(open(S.SPLITS + f'{i}.pkl', 'rb'))
        tr, va, te, items = sp['train'], sp['valid'], sp['test'], sp['items']
        sizes = dict(n_train=len(tr), n_valid=len(va), n_test=len(te), items=len(items), users=tr.user_id.nunique())
        rec = dict(n_train=r.n_train, n_valid=r.n_valid, n_test=r.n_test, items=r['items'], users=r.users)
        runs = [json.load(open(f)) for f in glob.glob(OUT + f'runs/{i}__*.json')]
        runs_ok = [x for x in runs if x['status'] == 'success']
        jsz = {(x['n_ratings'], x['n_valid_rows'], x['n_test_rows'], x['n_catalog_items']) for x in runs_ok}
        pred = S.predictors(tr, bool(r.has_timestamp), bool(r.has_ratings))['sc_rmse_norm_binary']
        ref = S.refs(tr, va, te, items, 10)['mostpop_test_ndcg@10']
        cand = [x for x in runs_ok if x['model'] in models]
        best = max(cand, key=lambda x: (x['valid_ndcg@10'], -models.index(x['model'])))
        checks = {
            'sizes split == instances.csv': all(sizes[k] == rec[k] for k in sizes),
            'sizes identical in every run JSON': jsz == {(len(tr), len(va), len(te), len(items))},
            'RMSE_SC norm recomputed == instances.csv': np.isclose(pred, r.sc_rmse_norm_binary, rtol=0, atol=1e-12),
            'most-popular NDCG@10 recomputed == instances.csv': np.isclose(ref, r['mostpop_test_ndcg@10'], rtol=0, atol=1e-12),
            'most-popular NDCG@10 == analysis table': np.isclose(ref, an.loc[i, 'mostpop_test_ndcg@10'], rtol=0, atol=1e-12),
            'best-of model == analysis table': best['model'] == an.loc[i, 'best_model'],
            'best-of NDCG@10 == analysis table': np.isclose(best['test_ndcg@10'], an.loc[i, 'best_test_ndcg@10'], rtol=0, atol=0),
        }
        print(f"{i}: sizes {sizes}; RMSE_SC norm {pred:.10f} (stored {r.sc_rmse_norm_binary:.10f}); "
              f"most-popular NDCG@10 {ref:.10f} (stored {r['mostpop_test_ndcg@10']:.10f}); best-of {best['model']} "
              f"NDCG@10 {best['test_ndcg@10']} (table {an.loc[i, 'best_model']} {an.loc[i, 'best_test_ndcg@10']})")
        for k, v in checks.items():
            print(f"   {'OK  ' if v else 'DIFF'} {k}")
            if not v:
                bad.append((i, k))
    print('ALIGNMENT', 'OK' if not bad else f'DIFFERENCES: {bad}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'main')
