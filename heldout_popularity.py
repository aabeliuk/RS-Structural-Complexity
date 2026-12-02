"""
Popularity of the held-out items, per dataset (no training).

For every test (and validation) row: the item's popularity percentile, by number of
training interactions, (a) within the whole catalog and (b) within the candidates the
user is ranked over (catalog minus the user's training + validation items, as in
RecBole's full ranking); 100 = most popular. Also the share of held-out items never seen
in training and the share of the catalog masked per user.

A random ranking puts the held-out item at candidate percentile 50 on average; a
most-popular ranking beats random only when held-out items sit above that.

Usage: python heldout_popularity.py ml-1m steam ...  -> results/baselines/heldout_popularity.csv
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd

import run_experiments as rx


def percentiles(rows, pop, seen_by_user, n_items):
    pct_cat, pct_cand, masked = [], [], []
    pop_sorted = np.sort(pop.to_numpy())
    for u, t in zip(rows['user_id'], rows['item_id']):
        pt = pop[t]
        below = np.searchsorted(pop_sorted, pt, side='left')            # strictly less popular
        tied = np.searchsorted(pop_sorted, pt, side='right') - below - 1
        pct_cat.append(100 * (below + 0.5 * tied) / (n_items - 1))
        hist = seen_by_user.get(u, set()) - {t}
        hp = pop.reindex(list(hist)).to_numpy() if hist else np.array([])
        b2 = below - (hp < pt).sum()
        t2 = tied - (hp == pt).sum()
        n_cand = n_items - len(hist)
        pct_cand.append(100 * (b2 + 0.5 * t2) / max(n_cand - 1, 1))
        masked.append(len(hist) / n_items)
    return np.array(pct_cat), np.array(pct_cand), np.array(masked)


def analyse(name):
    with open(rx.difficult_cache_path(name), 'rb') as f:
        d = pickle.load(f)
    tr, va, te = d['global_train_df'], d['global_valid_df'], d['global_test_df']
    items, test, valid, _ = rx.eval_catalog(tr, te, va)
    pop = tr['item_id'].value_counts().reindex(items, fill_value=0)
    seen = pd.concat([tr, valid])[['user_id', 'item_id']].drop_duplicates()
    seen_by_user = seen.groupby('user_id')['item_id'].apply(set)
    out = {'dataset': name, 'holdout_mode': d['holdout_mode'], 'catalog_items': len(items)}
    for part, rows in [('test', test), ('valid', valid)]:
        pc, pcand, masked = percentiles(rows, pop, seen_by_user, len(items))
        out.update({f'{part}_pct_catalog_median': np.median(pc),
                    f'{part}_pct_candidates_mean': pcand.mean(),
                    f'{part}_share_top10pct_of_candidates': (pcand >= 90).mean(),
                    f'{part}_unseen_in_train': float((~rows['item_id'].isin(tr['item_id'])).mean())})
        if part == 'test':
            out['catalog_share_masked_mean'] = masked.mean()
    # train interactions for comparison: how popular are ordinary training items?
    tr_pc = 100 * pop.rank(pct=True).reindex(tr['item_id']).to_numpy()
    out['train_pct_catalog_median'] = np.median(tr_pc)
    return out


if __name__ == '__main__':
    res = pd.DataFrame([analyse(n) for n in sys.argv[1:]])
    os.makedirs('results/baselines', exist_ok=True)
    res.to_csv('results/baselines/heldout_popularity.csv', index=False)
    pd.set_option('display.width', 250)
    print(res.round(3).to_string(index=False))
