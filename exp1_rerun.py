"""
Experiment 1 rerun with a fixed evaluation (option A: per-user 80/10/10 temporal split).

Instances: dataset_sampled_100k/<dataset>_sample<k>/<...>.inter (the 81 samples of the
original run; read only).

Per instance
  data     duplicate (user, item) pairs dropped, keeping the latest (last row when there
           is no timestamp). Per user, rows ordered by timestamp with ties broken by a
           seeded shuffle (seeded random order without timestamps), split 80/10/10 with
           RecBole's own rounding rule (dataset._calcu_split_ids): train / valid / test.
           Users who have seen every catalog item are dropped (RecBole cannot sample
           negatives for them); the count is recorded.
  files    the three splits are written once per instance and every model is trained and
           evaluated on them through run_experiments.run_single_experiment (RecBole
           benchmark files, no re-splitting; guards: no validation or test row in
           training, the same test rows and item catalog for every model; evaluation
           batching with the per-run equality check).
  metrics  structural metrics on the training file with the Experiment 1 code
           (RS_Benchmark/structural_perturbation/structural_perturbation.py, imported,
           not modified): p = 0.1, k = 50, 5 iterations, time-weighted sampling when the
           data has timestamps.
             binary   training matrix as 0/1 (alpha forced to 0 by the code)
             ratings  true ratings with alpha = 0.7 (only datasets with a `rating` column)
           columns: sc_rmse_raw_*, svd_rmse_*, sc_rmse_norm_* (= raw / svd), d_spec_*;
           plus sparsity, effective rank (k = 50), mean / median interactions per user,
           item-popularity Gini and normalised entropy.
  models   LightGCN NeuMF DMF CDAE MultiDAE RecVAE SGL FISM DGCF BPR EASE ItemKNN, RecBole
           defaults; up to 100 epochs, validation NDCG@10 every epoch, patience 10, best
           checkpoint restored; EASE reg_weight from {50, 250, 1000} on validation.
           Recorded: P/NDCG/MRR/R@10 on test, validation NDCG@10, best and last epoch,
           time. Plus the exact most-popular ranking (reference row, no training).

Usage
  python exp1_rerun.py prepare [instances...]           splits + structural metrics
  python exp1_rerun.py train   --models ... [instances]  resumable per instance x model
Outputs: results/exp1_rerun/{splits/, metrics.csv, runs/<instance>__<model>.json, failures.log}
"""

import argparse
import glob
import importlib.util
import json
import os
import pickle
import sys
import time
import traceback

import numpy as np
import pandas as pd

import run_experiments as rx

SRC = 'dataset_sampled_100k'
OUT = 'results/exp1_rerun/'
SPLITS = OUT + 'splits/'
RUNS = OUT + 'runs/'
MODELS = ['LightGCN', 'NeuMF', 'DMF', 'CDAE', 'MultiDAE', 'RecVAE', 'SGL', 'FISM', 'DGCF', 'BPR', 'EASE', 'ItemKNN']
SEED = 42
MAX_EPOCHS = 100

_spec = importlib.util.spec_from_file_location(
    'exp1_sp', 'RS_Benchmark/structural_perturbation/structural_perturbation.py')
exp1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp1)


# Datasets smaller than the 100k budget whose three sample files are byte-identical
# (results/exp1_check/sample_overlap.csv): run once, counted once.
IDENTICAL_SAMPLES = ['Amazon_Digital_Music', 'Amazon_Health_and_Personal_Care', 'ModCloth', 'epinions',
                     'RentTheRunway', 'lastfm']
BELOW_BUDGET = IDENTICAL_SAMPLES + ['Amazon_Books']          # fewer than 100k interactions
BELOW_10K = ['Amazon_Digital_Music', 'Amazon_Health_and_Personal_Care']


def instances():
    names = sorted(os.path.basename(d) for d in glob.glob(f'{SRC}/*_sample*'))
    return [n for n in names if not (n.rsplit('_sample', 1)[0] in IDENTICAL_SAMPLES and not n.endswith('_sample1'))]


def load_instance(name):
    f = glob.glob(f'{SRC}/{name}/*.inter')[0]
    df = pd.read_csv(f, sep='\t', low_memory=False)
    df.columns = [c.split(':')[0] for c in df.columns]
    if 'timestamp' not in df.columns and 'time_start' in df.columns:
        df = df.rename(columns={'time_start': 'timestamp'})
    keep = ['user_id', 'item_id'] + [c for c in ('rating', 'timestamp') if c in df.columns]
    df = df[keep].copy()
    df['user_id'] = df['user_id'].astype(str)
    df['item_id'] = df['item_id'].astype(str)
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
        if df['timestamp'].isna().all():
            df = df.drop(columns='timestamp')
    if 'rating' in df.columns:
        df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    else:
        df['rating'] = 1.0          # implicit data (RecBole needs the column); binary variant only
    return df.reset_index(drop=True)


def recbole_counts(n, ratios=(0.8, 0.1, 0.1)):
    """(train, valid, test) sizes from RecBole's _calcu_split_ids for one user."""
    cnt = [int(r * n) for r in ratios]
    cnt[0] = n - sum(cnt[1:])
    for i in range(1, len(ratios)):
        if cnt[0] <= 1:
            break
        if 0 < ratios[-i] * n < 1:
            cnt[-i] += 1
            cnt[0] -= 1
    return cnt


def split(df):
    rng = np.random.RandomState(SEED)
    df = df.assign(_tie=rng.rand(len(df)))
    has_ts = 'timestamp' in df.columns
    # duplicates: keep the latest (by timestamp, else the last row)
    order_cols = ['user_id', 'item_id'] + (['timestamp'] if has_ts else [])
    n0 = len(df)
    df = df.reset_index().sort_values(order_cols + ['index'], kind='stable').drop_duplicates(
        ['user_id', 'item_id'], keep='last').set_index('index')
    n_dup = n0 - len(df)
    # per-user order: timestamp with seeded tie-break, or seeded random order
    df = df.sort_values(['user_id'] + (['timestamp'] if has_ts else []) + ['_tie'], kind='stable')
    pos = df.groupby('user_id').cumcount().to_numpy()
    n = df.groupby('user_id')['user_id'].transform('count').to_numpy()
    counts = {k: recbole_counts(k) for k in np.unique(n)}
    n_train = np.array([counts[k][0] for k in n])
    n_valid = np.array([counts[k][1] for k in n])
    part = np.where(pos < n_train, 'train', np.where(pos < n_train + n_valid, 'valid', 'test'))
    df = df.drop(columns='_tie')
    tr, va, te = df[part == 'train'], df[part == 'valid'], df[part == 'test']
    assert not (set(tr.index) & (set(va.index) | set(te.index)))
    return tr, va, te, dict(rows_raw=n0, duplicates_dropped=n_dup, has_timestamp=has_ts)


def gini(x):
    x = np.sort(np.asarray(x, float))
    k = len(x)
    return float((2 * np.arange(1, k + 1) - k - 1) @ x / (k * x.sum()))


def structural(tr):
    has_ts = 'timestamp' in tr.columns
    base = tr[['user_id', 'item_id'] + (['timestamp'] if has_ts else [])].copy()
    out = {}
    R, _, _ = exp1.convert_to_sparse_matrix(base.assign(rating=1.0))
    R = R.astype('float32')
    out['sparsity'] = float(exp1.sparsity(R))
    out['effective_rank_k50'] = float(exp1.effective_rank(R, k=50))
    # binary (alpha = 0): uniform sampling is the primary value (EXP1_DESIGN clarification
    # of 2026-12-04); the recency-weighted run is kept as *_binary_recency where the data has
    # timestamps. ratings (alpha = 0.7): time-weighting for the value-shuffled part.
    variants = [('binary', base.assign(rating=1.0), 0.0, False)]
    if has_ts:
        variants.append(('binary_recency', base.assign(rating=1.0), 0.0, True))
    if 'rating' in tr.columns and tr['rating'].notna().all() and tr['rating'].nunique() > 1:
        variants.append(('ratings', base.assign(rating=tr['rating'].astype(float)), 0.7, has_ts))
    for vname, d, alpha, ts in variants:
        rmse, _, s_dist, _, rmse_svd, _, _, _ = exp1.analytical_structural_perturbation_v2(
            d, p=0.1, n_iterations=5, n_components=50, alpha=alpha, time_sampling=ts)
        out.update({f'sc_rmse_raw_{vname}': float(rmse), f'svd_rmse_{vname}': float(rmse_svd),
                    f'sc_rmse_norm_{vname}': float(rmse / rmse_svd), f'd_spec_{vname}': float(s_dist)})
    if has_ts:
        out['binary_recency_identical'] = all(out[f'{m}_binary'] == out[f'{m}_binary_recency'] for m in
                                              ['sc_rmse_raw', 'svd_rmse', 'd_spec'])
    per_user = tr.groupby('user_id').size()
    pop = tr.groupby('item_id').size().to_numpy()
    p = pop / pop.sum()
    out.update(mean_inter_per_user=float(per_user.mean()), median_inter_per_user=float(per_user.median()),
               gini_item_pop=gini(pop), entropy_item_pop=float(-(p * np.log(p)).sum() / np.log(len(p))))
    return out


def most_popular_reference(tr, va, te, items, K=10):
    """Most-popular ranking on the test rows: items ranked by training interactions, ties
    in catalog order, the user's training and validation items skipped; exact P/R/NDCG/MRR@10."""
    disc = 1.0 / np.log2(np.arange(2, K + 2))
    pop = tr['item_id'].value_counts().reindex(items, fill_value=0)
    order = pop.index[np.argsort(-pop.to_numpy(), kind='stable')]
    seen = pd.concat([tr, va])[['user_id', 'item_id']].groupby('user_id')['item_id'].apply(set)
    rows = []
    for u, g in te.groupby('user_id'):
        hist, pos = seen.get(u, set()), set(g.item_id)
        top = []
        for it in order:
            if it in hist and it not in pos:
                continue
            top.append(it)
            if len(top) == K:
                break
        hit = np.array([it in pos for it in top], float)
        idcg = disc[:min(len(pos), K)].sum()
        first = np.flatnonzero(hit)
        rows.append(dict(precision=hit.sum() / K, recall=hit.sum() / len(pos), ndcg=(hit * disc[:len(hit)]).sum() / idcg,
                         mrr=1.0 / (first[0] + 1) if len(first) else 0.0))
    r = pd.DataFrame(rows).mean()
    return {k: float(v) for k, v in r.items()}


def prepare(names):
    os.makedirs(SPLITS, exist_ok=True)
    mpath = OUT + 'metrics.csv'
    done = set(pd.read_csv(mpath).instance) if os.path.exists(mpath) else set()
    for name in names:
        if name in done:
            continue
        t0 = time.time()
        df = load_instance(name)
        tr, va, te, info = split(df)
        items, full_users = rx.catalog_and_full_users(tr, te, va)
        if full_users:
            tr, va, te = [x[~x.user_id.isin(full_users)] for x in (tr, va, te)]
        info.update(instance=name, dataset=name.rsplit('_sample', 1)[0], sample=int(name.rsplit('_sample', 1)[1]),
                    n_users=tr.user_id.nunique(), n_items_catalog=len(items), n_train=len(tr), n_valid=len(va),
                    n_test=len(te), users_dropped_full_catalog=len(full_users),
                    test_items_per_user=te.groupby('user_id').size().mean())
        with open(SPLITS + f'{name}.pkl', 'wb') as f:
            pickle.dump(dict(train=tr, valid=va, test=te, items=list(items)), f)
        info.update(structural(tr))
        ref = most_popular_reference(tr, va, te, items)
        info.update({f'mostpop_{k}@10': v for k, v in ref.items()})
        info['prepare_seconds'] = time.time() - t0
        # fixed column set: rows without the ratings variant must not shift the columns
        for c in ['sc_rmse_raw_ratings', 'svd_rmse_ratings', 'sc_rmse_norm_ratings', 'd_spec_ratings']:
            info.setdefault(c, np.nan)
        if os.path.exists(mpath):
            cols = list(pd.read_csv(mpath, nrows=0).columns)
            assert set(cols) == set(info), f'column mismatch: {set(cols) ^ set(info)}'
        else:
            cols = list(info)
        pd.DataFrame([info])[cols].to_csv(mpath, mode='a', header=not os.path.exists(mpath), index=False)
        print(f"{name}: {info['n_users']} users, {info['n_items_catalog']} items, train/valid/test "
              f"{info['n_train']}/{info['n_valid']}/{info['n_test']}, dup {info['duplicates_dropped']}, "
              f"{info['prepare_seconds']:.0f}s", flush=True)


def train(names, models):
    os.makedirs(RUNS, exist_ok=True)
    rx.CONFIG['epochs'] = MAX_EPOCHS
    # count epochs actually run = validation passes during fit (eval_step = 1); RecVAE calls
    # _train_epoch twice per epoch, so _train_epoch calls cannot be used
    import recbole.trainer.trainer as T
    counter = {'n': 0}
    orig = T.Trainer._valid_epoch

    def counting(self, *a, **k):
        counter['n'] += 1
        return orig(self, *a, **k)
    T.Trainer._valid_epoch = counting
    for name in names:
        with open(SPLITS + f'{name}.pkl', 'rb') as f:
            sp = pickle.load(f)
        for model in models:
            path = RUNS + f'{name}__{model}.json'
            if os.path.exists(path) and json.load(open(path)).get('status') == 'success':
                continue
            counter['n'] = 0
            t0 = time.time()
            res = rx.run_single_experiment(sp['train'], sp['test'], model, 'full', 100, len(sp['train']),
                                           catalog_df=sp['train'], valid_df=sp['valid'])
            res = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in res.items()}
            res.update(instance=name, model=model, seconds=time.time() - t0, epochs_run=counter['n'])
            with open(path, 'w') as f:
                json.dump(res, f, indent=1, default=str)
            if res['status'] != 'success':
                with open(OUT + 'failures.log', 'a') as f:
                    f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {name} {model}: {res.get('error')}\n")
            print(f"  {name} {model}: {res['status']} ndcg@10={res.get('ndcg', float('nan')):.4f} "
                  f"best_epoch={res.get('best_epoch')} epochs_run={counter['n']} {res['seconds']:.0f}s", flush=True)


BEST_SET = ['BPR', 'CDAE', 'DMF', 'ItemKNN', 'LightGCN', 'MultiDAE', 'NeuMF', 'RecVAE', 'SGL']
RUNS20 = OUT + 'runs_k20/'


def retrain20(names):
    """Retrain, with every top-k stored, the best-of model of each instance (highest
    validation NDCG@10 among BEST_SET in the stored runs) plus LightGCN and NeuMF. The
    stored @10 values must be reproduced; the deviation is recorded."""
    os.makedirs(RUNS20, exist_ok=True)
    rx.CONFIG['epochs'] = MAX_EPOCHS
    runs = pd.DataFrame([json.load(open(f)) for f in glob.glob(RUNS + '*.json')])
    ok = runs[(runs.status == 'success') & runs.model.isin(BEST_SET)]
    best = ok.loc[ok.groupby('instance').valid_ndcg10.idxmax()].set_index('instance').model
    for name in names:
        with open(SPLITS + f'{name}.pkl', 'rb') as f:
            sp = pickle.load(f)
        for model in dict.fromkeys([best[name], 'LightGCN', 'NeuMF']):
            path = RUNS20 + f'{name}__{model}.json'
            if os.path.exists(path) and json.load(open(path)).get('status') == 'success':
                continue
            t0 = time.time()
            res = rx.run_single_experiment(sp['train'], sp['test'], model, 'full', 100, len(sp['train']),
                                           catalog_df=sp['train'], valid_df=sp['valid'])
            res = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in res.items()}
            stored = json.load(open(RUNS + f'{name}__{model}.json'))
            if res['status'] == 'success':
                res['dev_at10_vs_stored'] = max(abs(res[m] - stored[m]) for m in ['precision', 'ndcg', 'mrr', 'recall'])
                res['same_best_epoch'] = res.get('best_epoch') == stored.get('best_epoch')
            res.update(instance=name, model=model, is_best_of=model == best[name], seconds=time.time() - t0)
            with open(path, 'w') as f:
                json.dump(res, f, indent=1, default=str)
            if res['status'] != 'success':
                with open(OUT + 'failures.log', 'a') as f:
                    f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} retrain20 {name} {model}: {res.get('error')}\n")
            print(f"  {name} {model}: {res['status']} ndcg@20={res.get('test_ndcg@20', float('nan')):.4f} "
                  f"dev@10={res.get('dev_at10_vs_stored')} {res['seconds']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['prepare', 'train', 'retrain20'])
    ap.add_argument('instances', nargs='*')
    ap.add_argument('--models', nargs='*', default=MODELS)
    a = ap.parse_args()
    names = a.instances or instances()
    if a.step == 'prepare':
        prepare(names)
    elif a.step == 'retrain20':
        retrain20(names)
    else:
        train(names, a.models)


if __name__ == '__main__':
    main()
