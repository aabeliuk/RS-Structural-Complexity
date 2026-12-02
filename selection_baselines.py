"""
Data-selection baselines for Experiment 2 (SC-guided sampling).

Each baseline assigns a score to every training interaction; the sampler then keeps
the best-scored interactions. No test interaction is ever used.

    popularity_head   per user, keep interactions with the most popular items
    popularity_tail   per user, keep interactions with the least popular items
    degree            global selection by user-degree x item-degree (the dense core),
                      with at least one interaction per user
    item_similarity   per user, keep interactions whose item is most similar (mean
                      cosine similarity of co-occurrence vectors) to the user's other
                      items; the "Sim" pruning baseline of the SVV paper
    svd_residual      per user, keep interactions with the lowest squared error of a
                      plain rank-k SVD of the training matrix (no perturbation);
                      plays the role of the "Pred" (reconstruction error) baseline
                      of the SVV paper
    loss_pruning      per user, keep interactions with the lowest BPR loss under a
                      matrix-factorisation scorer trained on the full training set.
                      This is the selection-time form of truncated loss (T-CE; Wang
                      et al., "Denoising implicit feedback for recommendation", WSDM
                      2021): T-CE drops the highest-loss interactions inside each
                      training step, here the same loss criterion is applied once to
                      choose the subset before training.

    tce_selection     per user, keep interactions with the lowest binary cross-entropy
                      loss under a matrix-factorisation scorer trained with the
                      pointwise CE loss and sampled negatives that T-CE is defined on
                      (Wang et al., WSDM 2021, Eq. 1 and Algorithm 1; factor size 32
                      as in the paper). T-CE discards the largest-loss observed
                      interactions inside each training iteration; this applies the
                      same criterion once, before training. Preferred over
                      loss_pruning (BPR loss), which is kept for comparison.

Scores from an external method (for example Shapley values from SVV; Zhang et al.,
KDD 2025) can be plugged in with `load_external_scores` and are used per user in
the same way.

All per-user baselines keep the same number of interactions per user as the
SC-Low / SC-High / Random / Temporal strategies in run_experiments.py, so every
strategy is compared at the same per-user budget. `degree` keeps the same total.

Only numpy, pandas and scipy are needed here; nothing depends on RecBole.
"""

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

from structural_perturbation import convert_to_sparse_matrix

PER_USER_BASELINES = ['popularity_head', 'popularity_tail', 'item_similarity', 'svd_residual',
                      'loss_pruning', 'tce_selection']
GLOBAL_BASELINES = ['degree']
ALL_BASELINES = PER_USER_BASELINES + GLOBAL_BASELINES


# =============================================================================
# SCORES  (higher score = kept first)
# =============================================================================

def popularity_scores(train_df):
    """Item popularity (number of training interactions of the item)."""
    return train_df['item_id'].map(train_df['item_id'].value_counts()).astype(float)


def degree_scores(train_df):
    """User degree x item degree in the training graph."""
    du = train_df['user_id'].map(train_df['user_id'].value_counts()).astype(float)
    di = train_df['item_id'].map(train_df['item_id'].value_counts()).astype(float)
    return du * di


def item_similarity_scores(train_df, chunk_size=2000):
    """
    Mean cosine similarity between the item of an interaction and the other items
    of the same user. Items are represented by their binary column of the training
    matrix (which users interacted with them). Interactions with items unlike the
    rest of the user's history get low scores and are pruned first.
    """
    from scipy.sparse import csr_matrix
    u_codes, _ = pd.factorize(train_df['user_id'])
    i_codes, _ = pd.factorize(train_df['item_id'])
    n_users, n_items = u_codes.max() + 1, i_codes.max() + 1
    B = csr_matrix((np.ones(len(train_df), dtype=np.float32), (u_codes, i_codes)),
                   shape=(n_users, n_items))
    B.data[:] = 1.0                                           # duplicates count once
    norms = np.sqrt(np.asarray(B.multiply(B).sum(axis=0)).ravel())
    Xn = B.multiply(1.0 / np.maximum(norms, 1e-12)).tocsc()   # unit-norm item columns
    G = (Xn.T @ Xn).tocsr()                                   # item x item cosine similarity
    n_u = np.asarray(B.sum(axis=1)).ravel()
    total = np.zeros(len(train_df))
    order = np.argsort(u_codes, kind='stable')
    bounds = np.searchsorted(u_codes[order], np.arange(0, n_users + chunk_size, chunk_size))
    for c, start in enumerate(range(0, n_users, chunk_size)):
        rows = order[bounds[c]:bounds[c + 1]]
        if len(rows) == 0:
            continue
        C = (B[start:start + chunk_size] @ G).toarray()       # sum of similarities to all user items
        total[rows] = C[u_codes[rows] - start, i_codes[rows]]
    others = np.maximum(n_u[u_codes] - 1, 1)
    return pd.Series((total - 1.0) / others, index=train_df.index)   # remove self-similarity


def svd_residual_scores(train_df, n_components=50, seed=42):
    """
    Negative squared error of a plain rank-k truncated SVD of the training matrix.
    Same matrix construction and rank rule as the SC score, but with no perturbation:
    this isolates what the perturbation step adds.
    """
    M, user_map, item_map = convert_to_sparse_matrix(train_df)
    M = M.astype('float32')
    k = max(1, min(n_components, int(min(M.shape) / 4)))
    v0 = np.random.RandomState(seed).rand(min(M.shape))     # fixed start vector: reproducible
    U, s, Vt = svds(M, k=k, v0=v0)
    rows = user_map[train_df['user_id']].values
    cols = item_map[train_df['item_id']].values
    pred = np.einsum('ij,j,ji->i', U[rows], s, Vt[:, cols])
    true = np.asarray(M[rows, cols]).ravel()
    return pd.Series(-(true - pred) ** 2, index=train_df.index)


def loss_pruning_scores(train_df, dim=64, epochs=20, lr=0.05, reg=1e-4,
                        batch_size=4096, n_eval_negatives=20, seed=42):
    """
    Negative per-interaction BPR loss under a matrix-factorisation scorer.

    A BPR-MF model is trained with SGD on all training interactions (uniform negative
    sampling). Each interaction (u, i) is then scored by its mean loss
    -log sigmoid(x_ui - x_uj) over `n_eval_negatives` sampled negatives j.
    High-loss interactions are the ones a model fits worst and are treated as noisy.
    """
    rng = np.random.RandomState(seed)
    u_codes, _ = pd.factorize(train_df['user_id'])
    i_codes, _ = pd.factorize(train_df['item_id'])
    n_users, n_items, n = u_codes.max() + 1, i_codes.max() + 1, len(train_df)
    P = 0.1 * rng.randn(n_users, dim)
    Q = 0.1 * rng.randn(n_items, dim)

    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            b = order[start:start + batch_size]
            u, i = u_codes[b], i_codes[b]
            j = rng.randint(0, n_items, size=len(b))
            pu, qi, qj = P[u], Q[i], Q[j]
            x = np.einsum('ij,ij->i', pu, qi - qj)
            g = 1.0 / (1.0 + np.exp(np.clip(x, -30, 30)))      # d(-log sigmoid(x)) / dx = -g
            gu = g[:, None] * (qi - qj) - reg * pu
            gi = g[:, None] * pu - reg * qi
            gj = -g[:, None] * pu - reg * qj
            np.add.at(P, u, lr * gu)
            np.add.at(Q, i, lr * gi)
            np.add.at(Q, j, lr * gj)

    loss = np.zeros(n)
    pos = np.einsum('ij,ij->i', P[u_codes], Q[i_codes])
    for _ in range(n_eval_negatives):
        j = rng.randint(0, n_items, size=n)
        x = pos - np.einsum('ij,ij->i', P[u_codes], Q[j])
        loss += np.logaddexp(0.0, -x)                          # -log sigmoid(x)
    return pd.Series(-loss / n_eval_negatives, index=train_df.index)


def tce_selection_scores(train_df, dim=32, epochs=30, lr=0.05, reg=1e-5,
                         batch_size=1024, seed=42):
    """
    Negative binary cross-entropy loss of each observed interaction under an MF
    scorer y_ui = sigmoid(p_u . q_i) trained with the pointwise CE loss, one
    uniformly sampled unobserved item per observed interaction (the loss T-CE
    truncates). For an observed interaction the CE loss is -log(y_ui), so low loss
    means high predicted score. Plain SGD is used instead of Adam.
    """
    rng = np.random.RandomState(seed)
    u_codes, _ = pd.factorize(train_df['user_id'])
    i_codes, _ = pd.factorize(train_df['item_id'])
    n_users, n_items, n = u_codes.max() + 1, i_codes.max() + 1, len(train_df)
    P = 0.1 * rng.randn(n_users, dim)
    Q = 0.1 * rng.randn(n_items, dim)
    sigmoid = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            b = order[start:start + batch_size]
            u = np.concatenate([u_codes[b], u_codes[b]])
            i = np.concatenate([i_codes[b], rng.randint(0, n_items, size=len(b))])
            y = np.concatenate([np.ones(len(b)), np.zeros(len(b))])
            pu, qi = P[u], Q[i]
            err = (y - sigmoid(np.einsum('ij,ij->i', pu, qi)))[:, None]   # -dCE/dx
            np.add.at(P, u, lr * (err * qi - reg * pu))
            np.add.at(Q, i, lr * (err * pu - reg * qi))

    x = np.einsum('ij,ij->i', P[u_codes], Q[i_codes])
    return pd.Series(-np.logaddexp(0.0, -x), index=train_df.index)       # -CE = log sigmoid(x)


def compute_baseline_scores(train_df, n_components=50, seed=42, baselines=None):
    """Return {baseline: pd.Series of scores indexed like train_df (higher = kept first)}."""
    baselines = baselines or ALL_BASELINES
    out = {}
    if 'popularity_head' in baselines:
        out['popularity_head'] = popularity_scores(train_df)
    if 'popularity_tail' in baselines:
        out['popularity_tail'] = -popularity_scores(train_df)
    if 'degree' in baselines:
        out['degree'] = degree_scores(train_df)
    if 'item_similarity' in baselines:
        out['item_similarity'] = item_similarity_scores(train_df)
    if 'svd_residual' in baselines:
        out['svd_residual'] = svd_residual_scores(train_df, n_components, seed)
    if 'loss_pruning' in baselines:
        out['loss_pruning'] = loss_pruning_scores(train_df, seed=seed)
    if 'tce_selection' in baselines:
        out['tce_selection'] = tce_selection_scores(train_df, seed=seed)
    return out


def load_external_scores(train_df, path):
    """
    Per-interaction scores produced by an external method, aligned to train_df.

    `path` is a CSV with columns user_id, item_id, score (higher = kept first).
    Ids are matched as strings. Duplicated (user, item) pairs are averaged.
    Training interactions without a score get the lowest score (kept last);
    the share of such interactions is printed.
    """
    ext = pd.read_csv(path)
    missing = {'user_id', 'item_id', 'score'} - set(ext.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    ext = (ext.assign(user_id=ext['user_id'].astype(str), item_id=ext['item_id'].astype(str))
           .groupby(['user_id', 'item_id'])['score'].mean())
    keys = pd.MultiIndex.from_arrays([train_df['user_id'].astype(str), train_df['item_id'].astype(str)])
    scores = pd.Series(ext.reindex(keys).to_numpy(), index=train_df.index)
    share = scores.isna().mean()
    print(f"  external scores {path}: {100 * (1 - share):.1f}% of training interactions matched")
    if share == 1.0:
        raise ValueError(f'{path}: no training interaction matched; check the id format')
    return scores.fillna(scores.min() - 1.0)


# =============================================================================
# SAMPLERS
# =============================================================================

def _ordered(train_df, scores, seed):
    """Training rows sorted by score (best first); ties broken at random, reproducibly."""
    rng = np.random.RandomState(seed)
    tie = pd.Series(rng.rand(len(train_df)), index=train_df.index)
    return (train_df.assign(_score=scores, _tie=tie)
            .sort_values(['_score', '_tie'], ascending=[False, True]))


def per_user_budget(train_df, sampling_rate):
    """Interactions kept per user: int(n_u * rate / 100), as in stratified_per_user_sample."""
    return (train_df.groupby('user_id', sort=False).size() * sampling_rate / 100).astype(int)


def sample_per_user(train_df, scores, sampling_rate, seed=42):
    """Keep, for each user, their int(n_u * rate / 100) best-scored interactions."""
    budget = per_user_budget(train_df, sampling_rate)
    d = _ordered(train_df, scores, seed)
    rank = d.groupby('user_id', sort=False).cumcount()
    keep = rank < d['user_id'].map(budget)
    return train_df.loc[d.index[keep.values]].sample(frac=1, random_state=seed)


def sample_global(train_df, scores, sampling_rate, seed=42):
    """
    Keep the globally best-scored interactions, with the same total as the per-user
    strategies. Every user that the per-user strategies keep retains at least one
    interaction (their best-scored one), so no user is removed from training.
    """
    budget = per_user_budget(train_df, sampling_rate)
    total = int(budget.sum())
    d = _ordered(train_df, scores, seed)
    d = d[d['user_id'].map(budget) > 0]
    first = ~d.duplicated('user_id')                    # each kept user's best interaction
    chosen = list(d.index[first.values][:total])
    remaining = total - len(chosen)
    if remaining > 0:
        chosen += list(d.index[~first.values][:remaining])
    return train_df.loc[chosen].sample(frac=1, random_state=seed)


def sample(train_df, scores_by_baseline, baseline, sampling_rate, seed=42):
    """Training sample for one baseline at one sampling rate (percent)."""
    scores = scores_by_baseline[baseline]
    if baseline in GLOBAL_BASELINES:
        return sample_global(train_df, scores, sampling_rate, seed)
    return sample_per_user(train_df, scores, sampling_rate, seed)
