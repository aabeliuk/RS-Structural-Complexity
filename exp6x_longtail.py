"""
Experiment 6 extension, Step 3 (EXP6_DESIGN.md amendment 1): long-tail evaluation at 50% kept on all 30 datasets,
25,000-item cap lifted (catalogs above it on the CPU, exp4_internal.ease_B CPU path). Evaluation unchanged
(exp6_train.evaluate: own EASE, reg_weight of the main study, ranking over the catalogue minus the user's kept training
and validation items; NDCG@10 on all test items and on test items outside the top 10% most popular items by clean
training counts). Training files: exp6_train.train_file (main), exp6x_train.condition (added).
Existing values of the 12 main datasets with <= 25,000 items (results/exp6/longtail/) are reused, not recomputed.
Order: H15 first (added: full, SC_low, pop_head), then the other rules and datasets.
  python exp6x_longtail.py gpu | cpu [rev]     (gpu: catalogs <= 25,000 items; cpu: larger, 4 BLAS threads)
"""
import json
import os
import pickle
import sys

import exp6_train as E6
import exp6x_train as X

OUT = 'results/exp6/ext30/longtail/'
MAIN = ['Amazon_Books', 'Amazon_Grocery_and_Gourmet_Food', 'Amazon_Movies_and_TV', 'BeerAdvocate', 'Behance',
        'DianPing', 'Food', 'GoodReads', 'RateBeer', 'RentTheRunway', 'Twitch-100k', 'anime', 'book-crossing',
        'lastfm', 'ml-1m', 'netflix', 'pinterest', 'steam', 'yahoo-music', 'yelp2022']
ADDED = X.ADDED
RULES = ['SC_low', 'pop_head', 'SC_high', 'SVDho_low', 'Sim', 'CE_low', 'Temporal', 'Random_s0', 'Random_s1', 'Random_s2',
         'Srel', 'comb', 'Srank', 'pop_tail']
_orig_train_file = E6.train_file


def train_file(ds, rule, q):
    if ds in ADDED and rule != 'full':
        tr, sp, base, info = X.condition(ds, f'B_{rule}_q{int(round(q * 100))}')
        return tr, sp
    return _orig_train_file(ds, rule, q)


E6.train_file = train_file


def n_items(ds):
    return len(pickle.load(open(f'results/exp1_study/splits/{ds}__b400k_s0.pkl', 'rb'))['items'])


def stored(ds, rule, q):
    return os.path.exists(f'results/exp6/longtail/{ds}__{rule}_q{q}.json')


def jobs():
    ts = {d: X.has_ts(d) for d in MAIN + ADDED}
    J = [(d, 'full', None) for d in ADDED] + [(d, r, 0.5) for d in ADDED for r in ('SC_low', 'pop_head')]
    J += [(d, r, 0.5) for d in ADDED for r in RULES[2:] if r != 'Temporal' or ts[d]]
    J += [(d, 'full', None) for d in MAIN] + [(d, r, 0.5) for d in MAIN for r in RULES if r != 'Temporal' or ts[d]]
    return [j for j in J if not stored(*j)]


def main(kind):
    os.makedirs(OUT, exist_ok=True)
    size = {d: n_items(d) for d in MAIN + ADDED}
    J = jobs()
    if len(sys.argv) > 2 and sys.argv[2] == 'rev':      # second process: same queue, reverse order
        J = J[::-1]
    for ds, rule, q in J:
        if (size[ds] > 25000) != (kind == 'cpu'):
            continue
        p = OUT + f'{ds}__{rule}_q{q}.json'
        if os.path.exists(p):
            continue
        r = E6.evaluate(ds, rule, q)
        r['n_items'] = size[ds]
        json.dump(r, open(p, 'w'))
        print('LT', ds, rule, q, r['device'], flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
