"""
Headroom vs structural metrics on the pilot datasets (first look; no training beyond
the full-data runs already done).

Structural metrics use the Experiment 1 code unchanged:
RS_Benchmark/structural_perturbation/structural_perturbation.py (imported from there),
with the settings of RS_Benchmark/run_recbole_group.compute_structural_metrics, which
computed the metrics stored next to the 22-algorithm results:
    p = 0.1, n_iterations = 1, n_components = 50, alpha = 0.7, effective_rank(k = 50),
    time_sampling on when the data has a timestamp column.
Also with n_iterations = 5 (the setting of RS_Benchmark/structural_perturbation/
run_perturbation_analysis.py, which produced the SC_RMSE heatmaps).
Input: the training rows of each pilot dataset (cache v6 global_train_df). Timestamps are
passed as unix seconds; datasets with a random hold-out (no timestamp column) are passed
without a timestamp, as in Experiment 1.

RMSE_SC = 'Structural Perturbation RMSE' (raw, as SC_RMSE in the heatmaps); also
norm_rmse = RMSE_SC / plain SVD RMSE; d_spec = 'Spectral Distance'.
Gini = Gini coefficient of item popularity (training interactions per item).
headroom = best full-data NDCG@10 of EASE and BPR / max(random, most-popular NDCG@10).

Usage: python headroom.py ml-1m steam ...  -> results/baselines/headroom.csv
"""

import importlib.util
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import run_experiments as rx

_spec = importlib.util.spec_from_file_location(
    'exp1_sp', 'RS_Benchmark/structural_perturbation/structural_perturbation.py')
exp1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp1)


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def metrics(name):
    with open(rx.difficult_cache_path(name), 'rb') as f:
        d = pickle.load(f)
    tr = d['global_train_df'][['user_id', 'item_id', 'rating', 'timestamp']].copy()
    if d['holdout_mode'] == 'temporal':
        tr['timestamp'] = tr['timestamp'].astype('int64').astype(float)     # unix seconds
    else:
        tr = tr.drop(columns='timestamp')
    R, _, _ = exp1.convert_to_sparse_matrix(tr)
    R = R.astype('float32')
    out = {'dataset': name, 'holdout_mode': d['holdout_mode'], 'explicit': tr['rating'].nunique() > 1,
           'sparsity': float(exp1.sparsity(R)), 'effective_rank_k50': float(exp1.effective_rank(R, k=50)),
           'gini_item_popularity': gini(tr['item_id'].value_counts().to_numpy())}
    for it in (1, 5):
        rmse, _, s_dist, _, rmse_svd, _, _, _ = exp1.analytical_structural_perturbation_v2(
            tr, p=0.1, n_iterations=it, n_components=50, alpha=0.7,
            time_sampling='timestamp' in tr.columns)
        out.update({f'RMSE_SC_it{it}': float(rmse), f'd_spec_it{it}': float(s_dist),
                    f'svd_rmse_it{it}': float(rmse_svd), f'norm_rmse_it{it}': float(rmse / rmse_svd)})
    return out


def main(names):
    rows = [metrics(n) for n in names]
    m = pd.DataFrame(rows).set_index('dataset')
    ref = pd.read_csv('results/baselines/reference_points.csv').set_index('dataset')
    full = pd.concat([pd.read_csv(f'results/baselines/runs/{n}_{a}.csv').query('sampling_rate == 100').head(1)
                      for n in names for a in ['EASE', 'BPR']])
    best = full.groupby('dataset').ndcg.max()
    m['best_model_ndcg10'] = best
    m['best_reference_ndcg10'] = ref[['ndcg10_random', 'ndcg10_most_pop']].max(axis=1)
    m['headroom'] = m.best_model_ndcg10 / m.best_reference_ndcg10
    m.to_csv('results/baselines/headroom.csv')
    pd.set_option('display.width', 250)
    print(m.round(4).to_string())
    cols = ['RMSE_SC_it1', 'norm_rmse_it1', 'd_spec_it1', 'RMSE_SC_it5', 'norm_rmse_it5', 'd_spec_it5',
            'svd_rmse_it1', 'sparsity', 'effective_rank_k50', 'gini_item_popularity']
    rho = pd.DataFrame([(c, *spearmanr(m[c], m['headroom'])) for c in cols],
                       columns=['metric', 'spearman_vs_headroom', 'p_value']).set_index('metric')
    rho.to_csv('results/baselines/headroom_spearman.csv')
    print(f"\nSpearman correlation with headroom (n = {len(m)} datasets)\n" + rho.round(3).to_string())


if __name__ == '__main__':
    main(sys.argv[1:])
