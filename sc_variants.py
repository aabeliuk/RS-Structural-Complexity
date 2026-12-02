"""
SC score variants for the pilot (EASE only), written as external scores so that
run_baselines.py samples them with the same per-user budgets as every other rule:

  sc_current          the cached SC score (check: must reproduce SC-Low)
  sc_seedavg          (a) SC squared error averaged over 3 partition seeds
                          (the cached run + seeds 1 and 2)
  sc_alpha0           (b) alpha = 0 (relocation only) on explicit datasets, seed 0
  sc_seedavg_alpha0   (c) both: alpha = 0, averaged over seeds 0, 1, 2 (explicit datasets)

On implicit datasets alpha is already forced to 0, so (b) = current and (c) = (a); those
files are not written and the variants are reported as identical there.

compute_difficult_ratings is called unchanged on the cached training rows (no new
hold-out: the split is disabled, the cache goes to a scratch directory). score = minus
the squared error (lower error = kept first, as SC-Low).

Usage: python sc_variants.py ml-1m steam ...
Output: cache/external_scores/<variant>_<dataset>.csv, cache/sc_variants/<dataset>_<run>.pkl
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd

import run_experiments as rx

RUN_DIR = 'cache/sc_variants/'
EXT_DIR = 'cache/external_scores/'


def errors_from(res):
    out = {}
    for d in res['per_user_difficulty'].values():
        out.update(d['squared_errors'])
    return pd.Series(out)


def sc_run(name, train_df, alpha, seed):
    path = os.path.join(RUN_DIR, f'{name}_alpha{alpha}_seed{seed}.pkl')
    if os.path.exists(path):
        return pd.read_pickle(path)
    orig_split, orig_cache, orig_alpha = rx.holdout_split, rx.CONFIG['cache_dir'], rx.CONFIG['alpha']
    rx.holdout_split = lambda df, mode, seed=42: (df, df.iloc[:0], df.iloc[:0])
    rx.CONFIG['cache_dir'], rx.CONFIG['alpha'] = RUN_DIR, alpha
    try:
        np.random.seed(seed)
        res = rx.compute_difficult_ratings(train_df, f'scvar_{name}', force_recompute=True, hold_out='temporal')
    finally:
        rx.holdout_split, rx.CONFIG['cache_dir'], rx.CONFIG['alpha'] = orig_split, orig_cache, orig_alpha
        tmp = rx.difficult_cache_path(f'scvar_{name}').replace(orig_cache, RUN_DIR)
        if os.path.exists(tmp):
            os.remove(tmp)
    err = errors_from(res).reindex(train_df.index)
    err.to_pickle(path)
    return err


def write(variant, name, train_df, err):
    out = pd.DataFrame({'user_id': train_df['user_id'], 'item_id': train_df['item_id'], 'score': -err})
    out.to_csv(os.path.join(EXT_DIR, f'{variant}_{name}.csv'), index=False)


def main(names):
    os.makedirs(RUN_DIR, exist_ok=True)
    os.makedirs(EXT_DIR, exist_ok=True)
    for name in names:
        with open(rx.difficult_cache_path(name), 'rb') as f:
            d = pickle.load(f)
        tr = d['global_train_df']
        explicit = tr['rating'].nunique() > 1
        cached = errors_from(d).reindex(tr.index)
        write('sc_current', name, tr, cached)
        s1 = sc_run(name, tr, rx.CONFIG['alpha'], 1)
        s2 = sc_run(name, tr, rx.CONFIG['alpha'], 2)
        write('sc_seedavg', name, tr, (cached + s1 + s2) / 3)
        rho = pd.DataFrame({'c': cached, 's1': s1, 's2': s2}).corr(method='spearman')
        line = (f"{name}: explicit={explicit} | Spearman between partition seeds: cached-s1 {rho.loc['c', 's1']:.3f}, "
                f"cached-s2 {rho.loc['c', 's2']:.3f}, s1-s2 {rho.loc['s1', 's2']:.3f}")
        if explicit:
            a = [sc_run(name, tr, 0.0, s) for s in (0, 1, 2)]
            write('sc_alpha0', name, tr, a[0])
            write('sc_seedavg_alpha0', name, tr, sum(a) / 3)
            line += f" | Spearman alpha0 (seed 0) vs cached {a[0].corr(cached, method='spearman'):.3f}"
        print(line, flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
