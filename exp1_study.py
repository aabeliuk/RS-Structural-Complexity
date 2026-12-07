"""
Experiment 1, pre-specified study (EXP1_DESIGN.md). Step 1: build instances, predictors
and baselines (no training, no correlation with performance).

Per dataset (raw file dataset/<name>/<name>.inter, read by run_experiments.load_inter_file,
ids as text):
  1. duplicates (user, item) dropped, keeping the latest (by timestamp; last row if the
     dataset has no timestamp column);
  2. 5-core filter (users and items with >= 5 interactions, iterated until stable);
  3. per budget (400k for the study, 200k for robustness arm 2) and seed (0, 1, 2): users in
     seeded random order with complete histories; the smallest number of users whose
     second 5-core pass reaches the budget (binary search; the k-core is monotone in the set
     of users). If even all users fall short, the dataset is used in full (seed 0 only);
  4. robustness arm 1: the whole 5-core data when it has at most 1,500,000 interactions;
  5. per-user 80/10/10 split ordered by timestamp, seeded tie-break; seeded random order
     without timestamps (exp1_rerun.split, RecBole rounding: >= 1 validation and 1 test row
     per user with >= 3 interactions); users who have seen the whole catalog dropped.
Exclusion: fewer than 500 items or fewer than 20,000 interactions after filtering.
Predictors (Experiment 1 code, RS_Benchmark/structural_perturbation): binary training
matrix, p = 0.1, alpha = 0, k = 50 (the code caps it at min(n, m) / 4), 5 iterations
(the code fixes its seed); time-weighted sampling when the data has timestamps, as in
Experiment 1. Secondary: raw RMSE_SC, SVD RMSE, ratings variant (true ratings, alpha 0.7)
where the dataset has non-constant ratings. Baselines on the training matrix. References
on validation and test, cutoffs 10 and 20: exact most-popular (training items masked for
validation, training + validation for test) and the analytic random ranking.

Usage: python exp1_study.py build [datasets...]
Outputs: results/exp1_study/{instances.csv, sizes.csv, splits/<instance>.pkl, build.log}
"""

import argparse
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import exp1_rerun as E
import run_experiments as rx

OUT = 'results/exp1_study/'
SPLITS = OUT + 'splits/'
DATASETS = ['Amazon_Books', 'Amazon_Digital_Music', 'Amazon_Grocery_and_Gourmet_Food',
            'Amazon_Health_and_Personal_Care', 'Amazon_Movies_and_TV', 'BeerAdvocate', 'Behance', 'DianPing',
            'Food', 'GoodReads', 'KDD2010-algebra2006_2007', 'ModCloth', 'RateBeer', 'RentTheRunway',
            'Twitch-100k', 'anime', 'book-crossing', 'douban', 'epinions', 'jester', 'lastfm', 'ml-1m',
            'netflix', 'pinterest', 'steam', 'yahoo-music', 'yelp2022']
# Amendment 2026-12-05 (EXP1_DESIGN.md): additions, server copies (largest variant available)
ADDITIONS = ['gowalla', 'foursquare_TKY', 'tmall-buy', 'retailrocket-view', 'ta-feng', 'mind', 'Amazon_Electronics']
BACKUPS = ['KGRec-music', 'Amazon_Clothing_Shoes_and_Jewelry', 'Alibaba-iFashion']   # in order, only if needed
DATASETS = DATASETS + ADDITIONS
# Second extension 2026-12-07 (EXP1_DESIGN.md), declared after the primary results were seen
ADDITIONS2 = ['KGRec-music', 'Amazon_Clothing_Shoes_and_Jewelry', 'Alibaba-iFashion']
BACKUPS2 = ['KGRec-sound', 'Amazon_Home_and_Kitchen']            # in order, only if one fails the size rule
DATASETS = DATASETS + ADDITIONS2
# per-dataset column names (to user_id / item_id / timestamp) and row filters of the additions
RENAME = {'ta-feng': {'customer_id': 'user_id', 'product_id': 'item_id', 'transaction_date': 'timestamp'},
          'foursquare_TKY': {'venue_id': 'item_id'}, 'retailrocket-view': {'visitor_id': 'user_id'}}
ROW_FILTER = {'mind': lambda d: d[d.label == 1]}     # MIND: clicked impressions only (label 0 = shown, not clicked)
BUDGET, ARM2_BUDGET, ARM1_MAX = 400_000, 200_000, 1_500_000
SEEDS = [0, 1, 2]
K_CORE = 5
MIN_ITEMS, MIN_INTER = 500, 20_000


def load(name):
    if name in RENAME or name in ROW_FILTER:
        df = pd.read_csv(f'dataset/{name}/{name}.inter', sep='\t', dtype=str)
        df.columns = [c.split(':')[0] for c in df.columns]
        df = df.rename(columns=RENAME.get(name, {}))
        if name in ROW_FILTER:
            df['label'] = pd.to_numeric(df.label)
            df = ROW_FILTER[name](df)
        df['rating'] = 1.0
        has_ts = 'timestamp' in df.columns
    else:
        df = rx.load_inter_file(name)
        has_ts = rx.holdout_mode(name) == 'temporal'
    df = df[['user_id', 'item_id', 'rating', 'timestamp']].copy()
    df['user_id'], df['item_id'] = df.user_id.astype(str), df.item_id.astype(str)
    if has_ts:
        df['timestamp'] = pd.to_numeric(df.timestamp, errors='coerce')
    else:
        df = df.drop(columns='timestamp')
    has_ratings = df.rating.notna().all() and df.rating.nunique() > 1
    # duplicates: keep the latest
    df = df.reset_index(drop=True)
    order = ['user_id', 'item_id'] + (['timestamp'] if has_ts else [])
    df = df.reset_index().sort_values(order + ['index'], kind='stable').drop_duplicates(
        ['user_id', 'item_id'], keep='last').drop(columns='index').reset_index(drop=True)
    return df, has_ts, has_ratings


def kcore(df, k=K_CORE):
    while True:
        u = df.user_id.map(df.user_id.value_counts())
        i = df.item_id.map(df.item_id.value_counts())
        keep = (u >= k) & (i >= k)
        if keep.all():
            return df
        df = df[keep]


def budget_sample(core, budget, seed):
    """Smallest prefix of seeded user order whose 5-core reaches the budget."""
    users = core.user_id.unique()
    order = users[np.random.RandomState(seed).permutation(len(users))]
    rank = pd.Series(np.arange(len(order)), index=order)
    r = core.user_id.map(rank).to_numpy()
    f = lambda n: kcore(core[r < n])
    full = f(len(order))
    if len(full) < budget:
        return full, len(order), True
    lo, hi = 1, len(order)                    # smallest n with |kcore(first n)| >= budget
    while lo < hi:
        mid = (lo + hi) // 2
        if len(f(mid)) >= budget:
            hi = mid
        else:
            lo = mid + 1
    return f(lo), lo, False


def refs(tr, va, te, items, K):
    """Most-popular (exact) and random (analytic) on validation and test."""
    out = {}
    empty = va.iloc[:0]
    for part, hist_va, pos in [('valid', empty, va), ('test', va, te)]:
        mp = E.most_popular_reference(tr, hist_va, pos, items, K=K)
        out.update({f'mostpop_{part}_{m}@{K}': v for m, v in mp.items()})
        disc = 1.0 / np.log2(np.arange(2, K + 2))
        seen = pd.concat([tr, hist_va]).groupby('user_id')['item_id'].nunique()
        rows = []
        for u, p in pos.groupby('user_id')['item_id'].nunique().items():
            N = len(items) - int(seen.get(u, 0))
            k = min(K, N)
            h = p / N
            mrr, none = 0.0, 1.0
            for r in range(1, k + 1):
                f = p / (N - r + 1)
                mrr += none * f / r
                none *= 1 - f
            rows.append((h * k / K, k / N, h * disc[:k].sum() / disc[:min(p, K)].sum(), mrr))
        out.update({f'random_{part}_{m}@{K}': v for m, v in zip(['precision', 'recall', 'ndcg', 'mrr'],
                                                                np.mean(rows, axis=0))})
    return out


def predictors(tr, has_ts, has_ratings):
    out = E.structural(tr if has_ratings else tr.assign(rating=1.0))
    # E.structural: binary variant always (alpha forced 0), ratings variant if ratings vary
    out['n_items_train'] = tr.item_id.nunique()
    out['n_users_train'] = tr.user_id.nunique()
    return out


def instance(name, tag, df, has_ts, has_ratings, info, save):
    n_users, n_items = df.user_id.nunique(), df.item_id.nunique()
    if n_items < MIN_ITEMS or len(df) < MIN_INTER:
        # excluded by the design: record the sizes only
        return dict(dataset=name, instance=f'{name}__{tag}', **info, rows=len(df), users=n_users, items=n_items,
                    inter_per_user=len(df) / n_users if n_users else np.nan, has_timestamp=has_ts,
                    has_ratings=has_ratings, excluded=True)
    tr, va, te, sinfo = E.split(df)
    items, full_users = rx.catalog_and_full_users(tr, te, va)
    if full_users:
        tr, va, te = [x[~x.user_id.isin(full_users)] for x in (tr, va, te)]
    row = dict(dataset=name, instance=f'{name}__{tag}', **info, rows=len(df), users=df.user_id.nunique(),
               items=len(items), n_train=len(tr), n_valid=len(va), n_test=len(te),
               inter_per_user=len(df) / df.user_id.nunique(), users_dropped_full_catalog=len(full_users),
               has_timestamp=has_ts, has_ratings=has_ratings,
               excluded=(len(items) < MIN_ITEMS) or (len(df) < MIN_INTER))
    t0 = time.time()
    row.update(predictors(tr, has_ts, has_ratings))
    for K in (10, 20):
        row.update(refs(tr, va, te, items, K))
    row['build_seconds'] = time.time() - t0
    if save:
        with open(SPLITS + f'{name}__{tag}.pkl', 'wb') as f:
            pickle.dump(dict(train=tr, valid=va, test=te, items=list(items)), f)
    return row


def build(name):
    t0 = time.time()
    df, has_ts, has_ratings = load(name)
    raw_rows, raw_users, raw_items = len(df), df.user_id.nunique(), df.item_id.nunique()
    core = kcore(df)
    size = dict(dataset=name, raw_rows_dedup=raw_rows, raw_users=raw_users, raw_items=raw_items,
                core_rows=len(core), core_users=core.user_id.nunique(), core_items=core.item_id.nunique(),
                has_timestamp=has_ts, has_ratings=has_ratings, arm1=len(core) <= ARM1_MAX)
    rows = []
    for budget, label, save in [(BUDGET, 'b400k', True), (ARM2_BUDGET, 'b200k', False)]:
        for seed in SEEDS:
            sample, n_users, exhausted = budget_sample(core, budget, seed)
            info = dict(budget=budget, seed=seed, users_sampled=n_users, used_in_full=exhausted, arm='study' if save else 'arm2')
            rows.append(instance(name, f'{label}_s{seed}', sample.reset_index(drop=True), has_ts, has_ratings, info, save))
            print(f"  {name} {label} s{seed}: {len(sample)} rows, users sampled {n_users}, full={exhausted}", flush=True)
            if exhausted:
                break                                   # used in full: one seed
    if size['arm1']:
        info = dict(budget=None, seed=0, users_sampled=size['core_users'], used_in_full=True, arm='arm1')
        rows.append(instance(name, 'full', core.reset_index(drop=True), has_ts, has_ratings, info, True))
    size['build_seconds'] = time.time() - t0
    print(f"{name}: done in {size['build_seconds']:.0f}s", flush=True)
    return size, rows


MODELS = ['ItemKNN', 'BPR', 'FISM', 'DMF', 'ENMF', 'NeuMF', 'NNCF', 'ConvNCF', 'CDAE', 'EASE', 'GCMC', 'SpectralCF',
          'NGCF', 'DGCF', 'LightGCN', 'SGL', 'SimpleX', 'MultiDAE', 'MultiVAE', 'MacridVAE', 'RecVAE', 'NCEPLRec']
FAMILY = {'ItemKNN': 'neighbourhood', 'BPR': 'latent factor', 'FISM': 'latent factor', 'DMF': 'latent factor',
          'ENMF': 'latent factor', 'NeuMF': 'neural', 'NNCF': 'neural', 'ConvNCF': 'neural', 'CDAE': 'neural',
          'EASE': 'neural', 'GCMC': 'graph', 'SpectralCF': 'graph', 'NGCF': 'graph', 'DGCF': 'graph', 'LightGCN': 'graph',
          'SGL': 'graph', 'SimpleX': 'graph', 'MultiDAE': 'VAE', 'MultiVAE': 'VAE', 'MacridVAE': 'VAE', 'RecVAE': 'VAE',
          'NCEPLRec': 'other'}


def train(names, models, runs_dir):
    """Train every model on every instance (resumable; one JSON per instance x model)."""
    import json
    import recbole.trainer.trainer as T
    os.makedirs(runs_dir, exist_ok=True)
    rx.CONFIG['epochs'] = E.MAX_EPOCHS
    counter = {'n': 0}
    orig = T.Trainer._valid_epoch

    def counting(self, *a, **k):                       # epochs = validation passes (eval_step 1)
        counter['n'] += 1
        return orig(self, *a, **k)
    T.Trainer._valid_epoch = counting
    for name in names:
        with open(SPLITS + f'{name}.pkl', 'rb') as f:
            sp = pickle.load(f)
        for model in models:
            path = runs_dir + f'{name}__{model}.json'
            if os.path.exists(path) and json.load(open(path)).get('status') == 'success':
                continue
            counter['n'] = 0
            t0 = time.time()
            res = rx.run_single_experiment(sp['train'], sp['test'], model, 'full', 100, len(sp['train']),
                                           catalog_df=sp['train'], valid_df=sp['valid'])
            res = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in res.items()}
            res.update(instance=name, model=model, family=FAMILY.get(model), seconds=time.time() - t0,
                       epochs_run=counter['n'])
            with open(path, 'w') as f:
                json.dump(res, f, indent=1, default=str)
            if res['status'] != 'success':
                with open(OUT + 'failures.log', 'a') as f:
                    f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {name} {model}: {res.get('error')}\n")
            print(f"  {name} {model}: {res['status']} test ndcg@10={res.get('ndcg', float('nan')):.4f} "
                  f"best_epoch={res.get('best_epoch')} epochs_run={counter['n']} {res['seconds']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['build', 'train'])
    ap.add_argument('datasets', nargs='*')
    ap.add_argument('--processes', type=int, default=6)
    ap.add_argument('--models', nargs='*', default=MODELS)
    ap.add_argument('--runs-dir', default=OUT + 'runs/')
    a = ap.parse_args()
    os.makedirs(SPLITS, exist_ok=True)
    if a.step == 'train':
        train(a.datasets, a.models, a.runs_dir)
        return
    names = a.datasets or DATASETS
    with Pool(a.processes) as pool:
        res = pool.map(build, names, chunksize=1)
    sizes = pd.DataFrame([s for s, _ in res])
    inst = pd.DataFrame([r for _, rows in res for r in rows])
    if a.datasets and os.path.exists(OUT + 'sizes.csv'):        # partial build: merge, replacing these datasets
        old_s, old_i = pd.read_csv(OUT + 'sizes.csv'), pd.read_csv(OUT + 'instances.csv')
        sizes = pd.concat([old_s[~old_s.dataset.isin(names)], sizes], ignore_index=True)
        inst = pd.concat([old_i[~old_i.dataset.isin(names)], inst], ignore_index=True)
    sizes.to_csv(OUT + 'sizes.csv', index=False)
    inst.to_csv(OUT + 'instances.csv', index=False)
    print(sizes.to_string(index=False))


if __name__ == '__main__':
    main()
