"""
Sanity checks for the SVV baseline (BASELINES_HANDOFF.md, SVV step C).

Planted noise: to each user's training interactions add 20% (rounded, at least one)
random items the user has not interacted with. On explicit data each planted
interaction gets a rating drawn from the dataset's training rating distribution.
Then score the noisy training set with
    SC          the SC score of run_experiments.compute_difficult_ratings (score = -error;
                the function is called unchanged, with the leave-one-out split disabled
                so that every noisy training interaction is scored)
    loss_pruning, svd_residual   selection_baselines.py
    svv         svv_scores.py (run in external/svv_env)
and report, per score, the share of planted interactions among each user's
lowest-scored 20% (pooled over users). A score with no information about the
planted interactions gives the planted share of the noisy set, 0.2 / 1.2 ~ 16.7%
(reported per dataset as `random_expected`).

Rank correlation: Spearman correlation of the SVV score with the SC score,
loss_pruning and svd_residual over the (clean) training interactions.

Usage (RS venv):
    python svv_sanity_checks.py prepare lastfm      # noisy set + SC/loss/svd scores on it
    external/svv_env/bin/python svv_scores.py --dataset lastfm --gpu 1 \
        --train-file cache/svv_checks/lastfm_noisy_train.pkl --tag check_noisy_lastfm
    python svv_sanity_checks.py report lastfm ml-1m

Outputs: cache/svv_checks/ (intermediate), results/baselines/svv_sanity_checks.csv
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import run_experiments as rx
import selection_baselines as sb

CHECK_DIR = 'cache/svv_checks/'
NOISE_SHARE = 0.2
SEED = 42


def cache_path(name):
    return os.path.join(rx.CONFIG['cache_dir'], f'difficult_ratings_{name}_v5_per_user_temporal.pkl')


def load_clean(name):
    with open(cache_path(name), 'rb') as f:
        return pickle.load(f)


def sc_scores_from(per_user):
    """score = -squared error (SC-Low keeps the lowest error first)."""
    out = {}
    for d in per_user.values():
        for idx, err in d['squared_errors'].items():
            out[idx] = -err
    return pd.Series(out)


def plant_noise(train_df, rng):
    items = train_df['item_id'].unique()
    explicit = train_df['rating'].nunique() > 1
    ratings = train_df['rating'].to_numpy()
    rows = []
    for u, g in train_df.groupby('user_id', sort=False):
        n = max(1, int(round(NOISE_SHARE * len(g))))
        cand = np.setdiff1d(items, g['item_id'].unique())
        if len(cand) == 0:
            continue
        for it in rng.choice(cand, size=min(n, len(cand)), replace=False):
            rows.append({'user_id': u, 'item_id': it,
                         'rating': rng.choice(ratings) if explicit else ratings[0]})
    planted = pd.DataFrame(rows)
    # timestamps of planted rows are not used by any score; give them the latest time
    planted['timestamp'] = train_df['timestamp'].max()
    noisy = pd.concat([train_df[['user_id', 'item_id', 'rating', 'timestamp']].assign(planted=False),
                       planted.assign(planted=True)], ignore_index=True)
    return noisy, explicit


def prepare(name):
    os.makedirs(CHECK_DIR, exist_ok=True)
    np.random.seed(SEED)
    rng = np.random.RandomState(SEED)
    clean = load_clean(name)
    noisy, explicit = plant_noise(clean['global_train_df'], rng)
    with open(os.path.join(CHECK_DIR, f'{name}_noisy_train.pkl'), 'wb') as f:
        pickle.dump(noisy[['user_id', 'item_id']], f)

    # SC score of the noisy set: compute_difficult_ratings unchanged, but with the
    # leave-one-out split disabled and the cache written to a scratch directory
    orig_split, orig_cache = rx.temporal_holdout_split, rx.CONFIG['cache_dir']
    rx.temporal_holdout_split = lambda df, leave_n_out=1, **kw: (df, df.iloc[:0])
    rx.CONFIG['cache_dir'] = CHECK_DIR
    try:
        res = rx.compute_difficult_ratings(noisy, f'check_noisy_{name}', force_recompute=True)
    finally:
        rx.temporal_holdout_split, rx.CONFIG['cache_dir'] = orig_split, orig_cache
    scores = pd.DataFrame({'planted': noisy['planted'], 'user_id': noisy['user_id'],
                           'item_id': noisy['item_id']})
    scores['sc'] = sc_scores_from(res['per_user_difficulty']).reindex(noisy.index)
    base = sb.compute_baseline_scores(noisy, n_components=rx.CONFIG['n_components'],
                                      seed=rx.CONFIG['random_seed'],
                                      baselines=['svd_residual', 'loss_pruning'])
    for k, v in base.items():
        scores[k] = v.reindex(noisy.index)
    scores.to_pickle(os.path.join(CHECK_DIR, f'{name}_noisy_scores.pkl'))
    print(f"{name}: {len(clean['global_train_df'])} clean + {int(noisy.planted.sum())} planted "
          f"interactions; explicit={explicit}; wrote {CHECK_DIR}{name}_noisy_*.pkl")


def bottom_share(df, col, rng):
    """Share of planted interactions among each user's lowest-scored 20% (pooled)."""
    hit = tot = 0
    for _, g in df.groupby('user_id', sort=False):
        n = max(1, int(round(NOISE_SHARE * len(g))))
        tie = rng.rand(len(g))                           # random tie-break
        order = np.lexsort((tie, g[col].to_numpy()))     # ascending score
        hit += int(g['planted'].to_numpy()[order[:n]].sum())
        tot += n
    return hit / tot


def report(names):
    rows = []
    for name in names:
        rng = np.random.RandomState(SEED)
        s = pd.read_pickle(os.path.join(CHECK_DIR, f'{name}_noisy_scores.pkl'))
        svv = pd.read_csv(os.path.join(rx.CONFIG['cache_dir'], 'external_scores',
                                       f'svv_check_noisy_{name}.csv'))
        s = s.merge(svv.rename(columns={'score': 'svv'}), on=['user_id', 'item_id'], how='left')
        row = {'dataset': name, 'check': 'planted share in lowest 20%',
               'random_expected': s['planted'].mean(), 'svv_matched': s['svv'].notna().mean()}
        for col in ['sc', 'loss_pruning', 'svd_residual', 'svv']:
            row[col] = bottom_share(s.dropna(subset=[col]), col, rng)
        rows.append(row)

        clean = load_clean(name)
        tr = clean['global_train_df']
        c = pd.DataFrame({'user_id': tr['user_id'], 'item_id': tr['item_id'],
                          'sc': sc_scores_from(clean['per_user_difficulty']).reindex(tr.index)})
        bpath = os.path.join(rx.CONFIG['cache_dir'], f'baseline_scores_{name}.pkl')
        if os.path.exists(bpath):
            with open(bpath, 'rb') as f:
                b = pickle.load(f)
        else:   # same call as run_baselines.baseline_scores, not cached here
            b = sb.compute_baseline_scores(tr, n_components=rx.CONFIG['n_components'],
                                           seed=rx.CONFIG['random_seed'],
                                           baselines=['svd_residual', 'loss_pruning'])
        for k in ['loss_pruning', 'svd_residual']:
            c[k] = b[k].reindex(tr.index)
        ext = pd.read_csv(os.path.join(rx.CONFIG['cache_dir'], 'external_scores', f'svv_{name}.csv'))
        c = c.merge(ext.rename(columns={'score': 'svv'}), on=['user_id', 'item_id'], how='left')
        row = {'dataset': name, 'check': 'Spearman with SVV (clean training set)',
               'svv_matched': c['svv'].notna().mean()}
        for col in ['sc', 'loss_pruning', 'svd_residual']:
            ok = c[[col, 'svv']].dropna()
            row[col] = spearmanr(ok[col], ok['svv'])[0]
        rows.append(row)
    out = pd.DataFrame(rows)
    os.makedirs('results/baselines', exist_ok=True)
    out.to_csv('results/baselines/svv_sanity_checks.csv', index=False)
    print(out.round(4).to_string(index=False))


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        for n in sys.argv[2:]:
            prepare(n)
    else:
        report(sys.argv[2:])
