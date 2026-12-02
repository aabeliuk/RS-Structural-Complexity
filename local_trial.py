"""
Quick local trial of the selection rules on a real dataset, WITHOUT RecBole or a GPU.

It runs the repo's own SC score (run_experiments.compute_difficult_ratings) and every
rule in selection_baselines.py, then trains EASE (closed form, numpy) on each selected
subset and evaluates it leave-one-out with full ranking. It is a smoke test and a
first look at the numbers, not a replacement for run_baselines.py: one model, one seed.

torch and recbole are replaced by empty stand-ins only so that run_experiments.py can
be imported; none of the RecBole training code is used.

Two views are printed:
  1. Selection rule: keep each user's best X% under each score, train on the subset,
     report RPA of NDCG@10 against training on all the data.
  2. Noise injection (protocol of the SVV paper, Zhang et al. KDD 2025): add k% random
     non-interacted items per user, prune the bottom k% under each score, report how
     much of the injected noise was removed and NDCG@10 after pruning.

Usage:
    python local_trial.py --ml100k                 # downloads MovieLens-100k (needs h5py)
    python local_trial.py --ml100k --implicit      # same, all ratings set to 1
    python local_trial.py --dataset ml-1m          # dataset/<name>/<name>.inter, preprocessed
                                                   # as in run_experiments.main()
Outputs: results/local_trial_<name>.csv
"""
import argparse, contextlib, io, os, sys, types, urllib.request

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

for _name in ['torch', 'seaborn', 'recbole', 'recbole.config', 'recbole.data', 'recbole.utils',
              'recbole.data.interaction', 'recbole.data.dataloader',
              'recbole.data.dataloader.general_dataloader']:
    try:
        __import__(_name)
    except Exception:
        sys.modules[_name] = types.ModuleType(_name)
if not hasattr(sys.modules['torch'], 'Tensor'):
    sys.modules['torch'].Tensor = type('Tensor', (), {})
for _mod, _names in {'recbole.config': ['Config'], 'recbole.data': ['create_dataset', 'data_preparation'],
                     'recbole.utils': ['init_seed', 'init_logger', 'get_model', 'get_trainer'],
                     'recbole.data.interaction': ['Interaction'],
                     'recbole.data.dataloader.general_dataloader': ['FullSortEvalDataLoader']}.items():
    for _n in _names:
        if not hasattr(sys.modules[_mod], _n):
            setattr(sys.modules[_mod], _n, lambda *a, **k: None)

import run_experiments as rx          # noqa: E402
import selection_baselines as sb      # noqa: E402

LABELS = {'difficult_inverse': 'SC-Low (ours)', 'difficult': 'SC-High', 'random': 'Random',
          'popularity_head': 'Popularity head', 'popularity_tail': 'Popularity tail',
          'degree': 'Degree core', 'item_similarity': 'Item similarity (Sim)',
          'svd_residual': 'SVD residual (Pred)', 'loss_pruning': 'Loss pruning (BPR)',
          'tce_selection': 'T-CE loss (selection)'}
CORE = ['difficult_inverse', 'difficult', 'random']
ML100K_URL = 'https://github.com/benfred/recommender_data/releases/download/v1.0/movielens_100k.hdf5'


def load_ml100k(implicit):
    import h5py
    path = os.path.join('dataset', 'movielens_100k.hdf5')
    if not os.path.exists(path):
        os.makedirs('dataset', exist_ok=True)
        print(f'downloading {ML100K_URL}')
        urllib.request.urlretrieve(ML100K_URL, path)
    f = h5py.File(path, 'r')['movie_user_ratings']
    data, ind, ptr = f['data'][:], f['indices'][:], f['indptr'][:]
    df = pd.DataFrame({'user_id': ind.astype(int),
                       'item_id': np.repeat(np.arange(len(ptr) - 1), np.diff(ptr)).astype(int),
                       'rating': data.astype(float), 'timestamp': 0})
    if implicit:
        df['rating'] = 1.0
    return df      # this copy of the data has no timestamps


def load_inter(name, implicit):
    df = rx.load_inter_file(name)
    df = rx.preprocess_data_balanced(
        df, target_interactions=rx.CONFIG['target_interactions'], min_r=rx.CONFIG['min_ratings'],
        min_total_ratings=rx.CONFIG['min_total_ratings_per_user'], min_items=rx.CONFIG['min_items'])
    df = df[['user_id', 'item_id', 'rating', 'timestamp']].drop_duplicates(['user_id', 'item_id'])
    if implicit:
        df['rating'] = 1.0
    return df


def order_for_split(df, seed=0):
    """
    compute_difficult_ratings holds out each user's LAST ROW. Put rows in time order
    per user (random order where timestamps tie or are missing) so the hold-out is the
    most recent interaction.
    """
    rs = np.random.RandomState(seed)
    ts = pd.to_numeric(pd.to_datetime(df['timestamp'], errors='coerce'), errors='coerce') \
        if not pd.api.types.is_numeric_dtype(df['timestamp']) else df['timestamp']
    return (df.assign(_t=np.asarray(ts, dtype='float64'), _r=rs.rand(len(df)))
            .sort_values(['user_id', '_t', '_r']).drop(columns=['_t', '_r']).reset_index(drop=True))


def sc_score(df, name):
    np.random.seed(rx.CONFIG['random_seed'])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        data = rx.compute_difficult_ratings(df, name, force_recompute=True)
    for line in buf.getvalue().split('\n'):
        if 'Perturbation per partition' in line or 'Binary' in line or 'SVD components' in line:
            print('   ', line.strip())
    pu = data['per_user_difficulty']
    err = pd.Series({i: e for d in pu.values() for i, e in d['squared_errors'].items()})
    return data['global_train_df'], data['global_test_df'], pu, err


def encoders(train, test):
    um = {v: k for k, v in enumerate(sorted(set(train.user_id) | set(test.user_id)))}
    im = {v: k for k, v in enumerate(sorted(set(train.item_id) | set(test.item_id)))}
    return (lambda d: (d.user_id.map(um).values, d.item_id.map(im).values)), len(um), len(im)


def ease_ndcg(train_ui, test_ui, n_users, n_items, lam=250.0, k=10):
    """EASE (Steck 2019) on binarised data; NDCG@k and Recall@k of the held-out item."""
    X = csr_matrix((np.ones(len(train_ui[0]), dtype=np.float32), train_ui), shape=(n_users, n_items))
    X.data[:] = 1.0
    G = (X.T @ X).toarray().astype(np.float64)
    G[np.diag_indices(n_items)] += lam
    P = np.linalg.inv(G)
    B = P / (-np.diag(P))
    B[np.diag_indices(n_items)] = 0.0
    S = X @ B
    S[X.nonzero()] = -np.inf
    tu, ti = test_ui
    rank = (S[tu] > S[tu, ti][:, None]).sum(1)
    hit = rank < k
    return float(np.mean(hit / np.log2(rank + 2))), float(hit.mean())


def selection_view(name, df, rates):
    train, test, pu, _ = sc_score(df, name)
    scores = sb.compute_baseline_scores(train, n_components=rx.CONFIG['n_components'])
    enc, nu, ni = encoders(train, test)
    te = enc(test)
    full = ease_ndcg(enc(train), te, nu, ni)
    rows = []
    for s in CORE + sb.ALL_BASELINES:
        for r in rates:
            smp = (rx.stratified_per_user_sample(train, pu, r, strategy=s) if s in CORE
                   else sb.sample(train, scores, s, r))
            nd, rc = ease_ndcg(enc(smp), te, nu, ni)
            rows.append({'view': 'selection', 'strategy': LABELS.get(s, s), 'rate': r, 'ndcg@10': nd,
                         'recall@10': rc, 'rpa_ndcg': 100 * (nd - full[0]) / full[0]})
    out = pd.DataFrame(rows)
    print(f"\n[1] Selection rule. EASE on all data: NDCG@10 {full[0]:.4f}, Recall@10 {full[1]:.4f}. "
          f"RPA of NDCG@10 (%) by sampling rate:")
    print(out.pivot(index='strategy', columns='rate', values='rpa_ndcg')
          .reindex([LABELS.get(s, s) for s in CORE + sb.ALL_BASELINES]).round(1).to_string())
    return out


def noise_view(name, df, k, implicit):
    rs = np.random.RandomState(1)
    test = df.groupby('user_id').tail(1)
    train = df.drop(test.index).assign(is_noise=0)
    items = np.array(sorted(df.item_id.unique()))
    seen = df.groupby('user_id').item_id.agg(set)
    noise = []
    for u, g in train.groupby('user_id'):
        cand = np.setdiff1d(items, list(seen[u]))
        n = min(int(np.ceil(k * len(g))), len(cand))
        for it in rs.choice(cand, n, replace=False):
            noise.append((u, it, 1.0 if implicit else float(rs.choice(train.rating.values)), g.timestamp.iloc[0], 1))
    noisy = pd.concat([train, pd.DataFrame(noise, columns=['user_id', 'item_id', 'rating', 'timestamp', 'is_noise'])])
    noisy = noisy.assign(_r=rs.rand(len(noisy)), _t=0)
    both = pd.concat([noisy, test.assign(is_noise=0, _r=0.0, _t=1)])          # test row last per user
    both = both.sort_values(['user_id', '_t', '_r']).drop(columns=['_r', '_t']).reset_index(drop=True)

    tr, te_df, _, err = sc_score(both, name + '_noise')
    assert len(te_df.merge(test, on=['user_id', 'item_id'])) == len(test), 'test set changed'
    scores = sb.compute_baseline_scores(tr, n_components=rx.CONFIG['n_components'])
    scores['difficult_inverse'], scores['difficult'] = -err.reindex(tr.index), err.reindex(tr.index)
    scores['random'] = pd.Series(np.random.RandomState(3).rand(len(tr)), index=tr.index)
    enc, nu, ni = encoders(tr, te_df)
    te = enc(te_df)
    clean = ease_ndcg(enc(tr[tr.is_noise == 0]), te, nu, ni)
    corrupt = ease_ndcg(enc(tr), te, nu, ni)
    rows = []
    for s in CORE + sb.ALL_BASELINES:
        pruned = scores[s].rank(method='first', pct=True) <= k          # bottom k% overall
        nd, _ = ease_ndcg(enc(tr[~pruned]), te, nu, ni)
        rows.append({'view': 'noise', 'strategy': LABELS.get(s, s), 'rate': int(100 * (1 - k)),
                     'noise_found_pct': 100 * tr.is_noise[pruned].sum() / tr.is_noise.sum(),
                     'ndcg@10': nd, 'vs_corrupted_pct': 100 * (nd - corrupt[0]) / corrupt[0]})
    out = pd.DataFrame(rows)
    print(f"\n[2] Noise injection, k = {int(100 * k)}%: injected items are {100 * tr.is_noise.mean():.1f}% "
          f"of the training data.\n    EASE NDCG@10: clean {clean[0]:.4f}, corrupted {corrupt[0]:.4f} "
          f"({100 * (corrupt[0] - clean[0]) / clean[0]:+.1f}%). Pruning the bottom {int(100 * k)}% under each "
          f"score (a random score finds {int(100 * k)}%):")
    print(out.set_index('strategy')[['noise_found_pct', 'ndcg@10', 'vs_corrupted_pct']]
          .round({'noise_found_pct': 1, 'ndcg@10': 4, 'vs_corrupted_pct': 1}).to_string())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--ml100k', action='store_true')
    g.add_argument('--dataset')
    ap.add_argument('--implicit', action='store_true', help='set every rating to 1')
    ap.add_argument('--rates', nargs='*', type=int, default=[10, 30, 50, 70, 90])
    ap.add_argument('--noise', type=float, default=0.20, help='k of the noise-injection view')
    args = ap.parse_args()

    rx.setup_directories()
    name = ('ml100k' if args.ml100k else args.dataset) + ('_implicit' if args.implicit else '')
    df = load_ml100k(args.implicit) if args.ml100k else load_inter(args.dataset, args.implicit)
    df = order_for_split(df)
    print(f"{name}: {df.user_id.nunique():,} users, {df.item_id.nunique():,} items, {len(df):,} interactions, "
          f"{df.rating.nunique()} distinct rating values")
    out = pd.concat([selection_view(name, df, args.rates), noise_view(name, df, args.noise, df.rating.nunique() == 1)])
    out.insert(0, 'dataset', name)
    path = os.path.join(rx.CONFIG['results_dir'], f'local_trial_{name}.csv')
    out.to_csv(path, index=False)
    print(f'\nwrote {path}')


if __name__ == '__main__':
    main()
