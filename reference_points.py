"""
Reference points per dataset, no training: size and density of the training set, and
NDCG@10 on the test rows of
    random      a uniformly random ranking (expected value, exact)
    most_pop    items ranked by their number of training interactions (expected value
                over random tie-breaking, exact)
Both rank over the same candidates RecBole ranks over in run_experiments: the fixed
item catalog (eval_catalog) minus the user's training and validation items, the test
item itself always being a candidate. Users dropped by eval_catalog are dropped here too.

Reads cache/difficult_ratings_<dataset>_<CACHE_VERSION>_per_user_temporal.pkl.
Usage: python reference_points.py ml-1m steam ...   ->  results/baselines/reference_points.csv
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd

import run_experiments as rx

K = 10
DISCOUNT = 1.0 / np.log2(np.arange(2, K + 2))          # rank 1..K


def expected_ndcg(n_greater, n_tied, n_cand):
    """Expected NDCG@K of one test item whose score is beaten by n_greater candidates and
    tied with n_tied others (random tie-break); n_cand only bounds the rank."""
    lo = n_greater + 1                                  # best possible rank
    hi = n_greater + n_tied + 1                         # worst possible rank
    ranks = np.arange(lo, min(hi, K) + 1)
    if len(ranks) == 0:
        return 0.0
    return DISCOUNT[ranks - 1].sum() / (hi - lo + 1)


def reference(name):
    with open(rx.difficult_cache_path(name), 'rb') as f:
        d = pickle.load(f)
    tr, va, te = d['global_train_df'], d['global_valid_df'], d['global_test_df']
    items, test, valid, n_dropped = rx.eval_catalog(tr, te, va)
    pop = tr['item_id'].value_counts().reindex(items, fill_value=0)
    pop_sorted = np.sort(pop.to_numpy())
    seen = pd.concat([tr, valid])[['user_id', 'item_id']].drop_duplicates()
    seen_by_user = seen.groupby('user_id')['item_id'].apply(set)

    nd_rand, nd_pop = [], []
    for u, t in zip(test['user_id'], test['item_id']):
        hist = seen_by_user.get(u, set()) - {t}
        n_cand = len(items) - len(hist)
        nd_rand.append(DISCOUNT[:min(K, n_cand)].sum() / n_cand)
        pt = pop[t]
        hist_pop = pop.reindex(list(hist)).to_numpy() if hist else np.array([])
        n_greater = (len(pop_sorted) - np.searchsorted(pop_sorted, pt, side='right')) - (hist_pop > pt).sum()
        n_tied = (np.searchsorted(pop_sorted, pt, side='right') - np.searchsorted(pop_sorted, pt, side='left')
                  - 1 - (hist_pop == pt).sum())
        nd_pop.append(expected_ndcg(n_greater, n_tied, n_cand))

    n_users, n_items = tr['user_id'].nunique(), tr['item_id'].nunique()
    return {
        'dataset': name, 'holdout_mode': d['holdout_mode'],
        'explicit': tr['rating'].nunique() > 1,
        'users': n_users, 'items_train': n_items, 'catalog_items': len(items),
        'train_rows': len(tr), 'valid_rows': len(valid), 'test_rows': len(test),
        'test_users_dropped': n_dropped,
        'interactions_per_user': len(tr) / n_users,
        'density': len(tr) / (n_users * n_items),
        'test_items_unseen_in_train': float((~test['item_id'].isin(tr['item_id'])).mean()),
        'test_pair_also_in_train': float(pd.MultiIndex.from_frame(test[['user_id', 'item_id']]).isin(
            pd.MultiIndex.from_frame(tr[['user_id', 'item_id']])).mean()),
        'ndcg10_random': float(np.mean(nd_rand)),
        'ndcg10_most_pop': float(np.mean(nd_pop)),
    }


if __name__ == '__main__':
    rows = [reference(n) for n in sys.argv[1:]]
    out = pd.DataFrame(rows)
    os.makedirs('results/baselines', exist_ok=True)
    path = 'results/baselines/reference_points.csv'
    if os.path.exists(path):
        old = pd.read_csv(path)
        out = pd.concat([old[~old['dataset'].isin(out['dataset'])], out], ignore_index=True)
    out.to_csv(path, index=False)
    pd.set_option('display.width', 250)
    print(out.round(4).to_string(index=False))
