"""
Sampling pilot: does user-level sampling with complete histories keep the model vs
most-popular gap that interaction-level 100k sampling loses?

For a raw dataset (dataset/<name>/<name>.inter), draw N random users (seeded) and keep
their complete histories; then the exp1_rerun pipeline unchanged: duplicates dropped
keeping the latest, per-user 80/10/10 temporal split (RecBole rounding, seeded tie-break),
fixed catalog, exact most-popular reference, RecBole defaults with early stopping on
validation NDCG@10 (max 100 epochs, patience 10), EASE reg_weight from {50, 250, 1000}.

Usage: python sampling_pilot.py <dataset> --users 1207 2400 --seeds 0 1 2 --models LightGCN BPR ItemKNN EASE
Output: results/exp1_rerun/sampling_pilot/<dataset>/<users>u_s<seed>__<model>.json, splits.csv
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import exp1_rerun as E
import run_experiments as rx


def load_raw(name):
    df = pd.read_csv(f'dataset/{name}/{name}.inter', sep='\t', low_memory=False)
    df.columns = [c.split(':')[0] for c in df.columns]
    if 'timestamp' not in df.columns and 'time_start' in df.columns:
        df = df.rename(columns={'time_start': 'timestamp'})
    df = df[['user_id', 'item_id'] + [c for c in ('rating', 'timestamp') if c in df.columns]].copy()
    df['user_id'], df['item_id'] = df.user_id.astype(str), df.item_id.astype(str)
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_numeric(df.timestamp, errors='coerce')
    if 'rating' in df.columns:
        df['rating'] = pd.to_numeric(df.rating, errors='coerce')
    else:
        df['rating'] = 1.0
    return df


def kcore(df, k):
    """Iteratively drop users and items with fewer than k interactions."""
    while True:
        u = df.user_id.map(df.user_id.value_counts())
        i = df.item_id.map(df.item_id.value_counts())
        keep = (u >= k) & (i >= k)
        if keep.all():
            return df
        df = df[keep]


def budget_sample(df, budget, seed):
    """Users in seeded random order, complete histories, until the budget is reached."""
    per_user = df.groupby('user_id').size()
    order = per_user.index.to_numpy()[np.random.RandomState(seed).permutation(len(per_user))]
    cum = per_user.reindex(order).cumsum().to_numpy()
    n = int(np.searchsorted(cum, budget) + 1)          # first prefix whose total reaches the budget
    return df[df.user_id.isin(set(order[:n]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--users', nargs='+', type=int, default=[])
    ap.add_argument('--kcore', type=int, default=None, help='k-core, then budget sampling, then k-core again')
    ap.add_argument('--budgets', nargs='+', type=int, default=[])
    ap.add_argument('--ease-max-items', type=int, default=25000)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--models', nargs='+', default=['LightGCN', 'BPR', 'ItemKNN', 'EASE'])
    a = ap.parse_args()
    out = f'results/exp1_rerun/sampling_pilot/{a.dataset}/'
    os.makedirs(out, exist_ok=True)
    raw = load_raw(a.dataset)
    users_all = np.array(sorted(raw.user_id.unique()))
    rx.CONFIG['epochs'] = E.MAX_EPOCHS
    plans = [('users', n) for n in a.users] + [('budget', b) for b in a.budgets]
    if a.kcore:
        t0 = time.time()
        core = kcore(raw, a.kcore)
        print(f"{a.dataset}: raw {len(raw)} rows / {raw.user_id.nunique()} users / {raw.item_id.nunique()} items; "
              f"{a.kcore}-core {len(core)} rows / {core.user_id.nunique()} users / {core.item_id.nunique()} items "
              f"({time.time() - t0:.0f}s)", flush=True)
    for kind, n in plans:
        for seed in a.seeds:
            if kind == 'users':
                tag = f'{n}u_s{seed}'
                pick = np.random.RandomState(seed).choice(users_all, n, replace=False)
                df = raw[raw.user_id.isin(set(pick))].reset_index(drop=True)
            else:
                tag = f'{a.kcore}core_{n // 1000}k_s{seed}'
                df = kcore(budget_sample(core, n, seed), a.kcore).reset_index(drop=True)
            tr, va, te, info = E.split(df)
            items, full = rx.catalog_and_full_users(tr, te, va)
            if full:
                tr, va, te = [x[~x.user_id.isin(full)] for x in (tr, va, te)]
            mp = E.most_popular_reference(tr, va, te, items)
            row = dict(variant=tag, users=n if kind == 'users' else df.user_id.nunique(), kcore=a.kcore,
                       budget=n if kind == 'budget' else None, seed=seed, rows=len(df),
                       inter_per_user=len(df) / df.user_id.nunique(), n_train=len(tr), n_valid=len(va), n_test=len(te),
                       test_users=te.user_id.nunique(), n_items=len(items), users_dropped_full=len(full),
                       **{f'mostpop_{k}': v for k, v in mp.items()})
            sp = out + ('splits.csv' if kind == 'users' else 'splits_kcore.csv')   # different columns
            pd.DataFrame([row]).to_csv(sp, mode='a', header=not os.path.exists(sp), index=False)
            print(f"{a.dataset} {tag}: {len(df)} rows, {len(items)} items, train/valid/test {len(tr)}/{len(va)}/{len(te)}, "
                  f"most-popular NDCG@10 {mp['ndcg']:.4f} Recall@10 {mp['recall']:.4f}", flush=True)
            for m in a.models:
                if m == 'EASE' and len(items) > a.ease_max_items:
                    print(f"  {tag} EASE: skipped ({len(items)} items > {a.ease_max_items})", flush=True)
                    continue
                path = out + f'{tag}__{m}.json'
                if os.path.exists(path) and json.load(open(path)).get('status') == 'success':
                    continue
                t0 = time.time()
                r = rx.run_single_experiment(tr, te, m, 'full', 100, len(tr), catalog_df=tr, valid_df=va)
                r = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in r.items()}
                r.update(variant=tag, users=n if kind == 'users' else df.user_id.nunique(), kcore=a.kcore,
                         budget=n if kind == 'budget' else None, seed=seed, model=m, seconds=time.time() - t0)
                with open(path, 'w') as f:
                    json.dump(r, f, indent=1, default=str)
                print(f"  {tag} {m}: {r['status']} NDCG@10 {r.get('ndcg', float('nan')):.4f} "
                      f"Recall@10 {r.get('recall', float('nan')):.4f} {r['seconds']:.0f}s {r.get('error', '')}", flush=True)


if __name__ == '__main__':
    main()
