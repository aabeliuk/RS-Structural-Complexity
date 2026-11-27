"""
Approximation check for the first-order spectral correction (Section 3.4).

The structural-perturbation method estimates the singular values of the
original matrix M from the SVD of the perturbed matrix M^P = U S V^T:

    sigma_i(M)^2 - sigma_i^2  ~=  v_i^T (G - G^P) v_i          (first order)
    sigma_tilde_i := sqrt(sigma_i^2 + v_i^T (G - G^P) v_i) = ||M v_i||

This script measures how accurate that estimate is. For every dataset and
every configuration (p, alpha, k, seed) it compares

    sigma(M^P)      uncorrected spectrum of the perturbed matrix
    sigma_tilde     corrected spectrum (compute_perturbation_impact)
    sigma(M)        exact spectrum of the original matrix (ground truth)

and reports
    1. relative error of sigma_tilde vs sigma(M), with and without correction
       (overall, signed bias, and split into the top 10% largest singular
       values vs the rest, since the first-order rule degrades with small gaps)
    2. d_spec (approximate) vs its exact counterpart mean|sigma(M) - sigma(M^P)|
    3. RMSE on perturbed entries using sigma_tilde vs using the exact sigma(M)
    4. the fixed-singular-vector assumption (Delta U ~ 0, Delta V ~ 0):
         a. principal angles between the top-k singular subspaces of M^P and M,
            for the right (V) and the left (U) vectors
         b. per-vector alignment |v_i(M) . v_i(M^P)| and |u_i(M) . u_i(M^P)|,
            matched by rank, split into leading vs remaining components
         c. off-diagonal share of B = U^T M V (M written in the basis of M^P);
            B is diagonal exactly when the assumption holds
    5. wall-clock cost of the correction vs recomputing the SVD of M

Outputs (all regenerated deterministically from the fixed seeds):
    results/approximation_check.csv              one row per run
    results/approximation_check_summary.csv      mean over seeds
    results/approximation_check_components.csv   per-component values (default config)
    results/approximation_check_table.tex        LaTeX table (default config)
    plots/approximation_fixed_vectors_sweeps.{pdf,png}  sin(theta) and off-diagonal share vs p, alpha, k
    plots/approximation_alignment_by_rank.{pdf,png}     per-vector alignment by component rank
    plots/approximation_error_sweeps.{pdf,png}   error vs p, alpha, k
    plots/approximation_dspec_vs_exact.{pdf,png} d_spec vs exact shift
    plots/approximation_cost.{pdf,png}           correction vs SVD time

Usage:
    python approximation_check.py                    # datasets in DATASETS + synthetic
    python approximation_check.py --datasets ml-1m lastfm
    python approximation_check.py --quick            # small smoke test
    python approximation_check.py --plot-only        # rebuild figures/tables from the CSV
"""

import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles
from scipy.sparse.linalg import svds
from scipy.stats import spearmanr

from structural_perturbation import (
    convert_to_sparse_matrix,
    compute_perturbation_impact,
    sample_zero_forever,
)

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    # Real datasets (RecBole .inter files under dataset/<name>/<name>.inter).
    # Missing datasets are skipped with a warning.
    'datasets': [
        'Amazon_Health_and_Personal_Care',
        'Amazon_Grocery_and_Gourmet_Food',
        'book-crossing',
        'lastfm',
        'ModCloth',
        'pinterest',
        'RateBeer',
        'steam',
        'yelp2022',
        'Behance',
        'mind',
        'ml-1m',
        'Food',
        'Twitch-100k',
        'epinions',
        'anime',
        'RentTheRunway',
        'BeerAdvocate',
        'yahoo-music',
        'Amazon_Books',
        'Amazon_Movies_and_TV',
        'GoodReads',
        'douban',
        'netflix',
        # present under dataset/ and in RS_Benchmark (27 datasets in total)
        'Amazon_Digital_Music',
        'DianPing',
        'jester',
    ],

    # Same preprocessing budget as run_experiments.py
    'target_interactions': 100000,
    'min_ratings': 5,
    'min_total_ratings_per_user': 11,

    # Default configuration used in the paper
    'p': 0.1,
    'alpha': 0.7,
    'n_components': 50,

    # One-at-a-time sweeps around the default configuration
    'p_values': [0.01, 0.05, 0.1, 0.2, 0.3, 0.5],
    'alpha_values': [0.0, 0.3, 0.7, 1.0],
    'k_values': [10, 25, 50, 100],

    'seeds': [42, 43, 44],

    # Synthetic matrices: rank-r signal plus Gaussian noise, ratings in 1..5.
    # noise = None gives a matrix with i.i.d. random ratings (no structure).
    'synthetic': {
        'n_users': 2000,
        'n_items': 1000,
        'rank': 3,
        'density': 0.05,            # 100k interactions, as for the real datasets
        'noise_levels': [0.0, 1.0, 3.0, None],
    },

    'data_path': 'dataset/',
    'results_dir': 'results/',
    'plots_dir': 'plots/',
}

# Colours: corrected vs uncorrected (colour-blind safe; also separated by marker
# and line style so the figures survive greyscale printing).
COLOR_CORRECTED = '#257de0'
COLOR_UNCORRECTED = '#f47230'
COLOR_THIRD = '#00b894'
COLOR_NEUTRAL = '#6b6b6b'


# =============================================================================
# DATA
# =============================================================================

def load_inter_file(dataset_name, data_path):
    """Minimal copy of run_experiments.load_inter_file (no torch/recbole needed)."""
    inter_file = os.path.join(data_path, dataset_name, f'{dataset_name}.inter')
    if not os.path.exists(inter_file):
        raise FileNotFoundError(inter_file)
    df = pd.read_csv(inter_file, sep='\t')
    df.columns = [c.split(':')[0] for c in df.columns]
    mappings = {
        'artist_id': 'item_id', 'movie_id': 'item_id', 'book_id': 'item_id',
        'product_id': 'item_id', 'track_id': 'item_id', 'song_id': 'item_id',
        'student_id': 'user_id', 'problem_hierarchy': 'item_id',
        'anonymous_user_id': 'user_id',
    }
    for old, new in mappings.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})
    if 'rating' not in df.columns:
        df['rating'] = 1.0
    if 'timestamp' not in df.columns:
        df['timestamp'] = range(len(df))
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    df = df[df['rating'].notna() & np.isfinite(df['rating'])]
    return df[['user_id', 'item_id', 'rating', 'timestamp']]


def preprocess(df, preprocess_mode):
    """
    'balanced': the density-aware subsampling used in the paper
                (run_experiments.preprocess_data_balanced; needs torch + recbole
                because of that module's imports).
    'random'  : uniform random sample of interactions (fallback).
    'none'    : use the dataset as is.
    """
    target = CONFIG['target_interactions']
    if preprocess_mode == 'balanced':
        try:
            from run_experiments import preprocess_data_balanced
            df = preprocess_data_balanced(
                df, target_interactions=target, min_r=CONFIG['min_ratings'],
                min_total_ratings=CONFIG['min_total_ratings_per_user'])
        except ImportError as e:
            print(f"  WARNING: cannot import run_experiments ({e}); "
                  f"falling back to uniform random sampling.")
            preprocess_mode = 'random'
    if preprocess_mode == 'random' and len(df) > target:
        df = df.sample(n=target, random_state=CONFIG['seeds'][0])
    # One row per (user, item), numeric timestamps, clean index
    df = df.copy()
    if pd.api.types.is_datetime64_any_dtype(df['timestamp']):
        df['timestamp'] = df['timestamp'].astype('int64') / 1e9
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce').fillna(0.0)
    df = df.sort_values('timestamp').drop_duplicates(['user_id', 'item_id'], keep='last')
    return df.reset_index(drop=True)


def make_synthetic(noise, seed=0):
    """Rank-r user/item factors plus noise, observed on a random support."""
    s = CONFIG['synthetic']
    rng = np.random.RandomState(seed)
    n, m, r = s['n_users'], s['n_items'], s['rank']
    nnz = int(s['density'] * n * m)
    flat = rng.choice(n * m, size=nnz, replace=False)
    rows, cols = flat // m, flat % m
    if noise is None:
        vals = rng.randint(1, 6, size=nnz).astype(float)
    else:
        P, Q = rng.randn(n, r), rng.randn(m, r)
        raw = np.einsum('ij,ij->i', P[rows], Q[cols]) / np.sqrt(r)
        raw = raw + noise * rng.randn(nnz)
        # map to a 1..5 scale by quantiles so every level has the same marginals
        ranks = raw.argsort().argsort() / (nnz - 1)
        vals = np.clip(np.floor(ranks * 5) + 1, 1, 5)
    return pd.DataFrame({'user_id': rows, 'item_id': cols, 'rating': vals,
                         'timestamp': rng.rand(nnz)})


# =============================================================================
# PERTURBATION (mirrors analytical_structural_perturbation_v2)
# =============================================================================

def perturb(train_df, M, user_map, item_map, p, alpha, time_sampling=True):
    """
    Build the perturbed matrix M^P exactly as analytical_structural_perturbation_v2
    does (value shuffle of alpha*p, relocation of (1-alpha)*p, time-weighted value
    sampling). Uses the global numpy RNG; seed it before calling.

    Returns M_P (csr) and the array of perturbed (row, col) indices.
    """
    df_random = train_df.copy()
    num_value = int(M.nnz * p * alpha)

    ts = df_random['timestamp'].astype('float64')
    norm_ts = (ts - ts.min()) / (ts.max() - ts.min() + 1e-9)
    probabilities = None
    if time_sampling and norm_ts.sum() > 0 and (norm_ts > 0).sum() >= num_value:
        probabilities = (norm_ts / norm_ts.sum()).values

    indices = np.random.choice(df_random.index, size=num_value, replace=False, p=probabilities)
    df_random.loc[indices, 'rating'] = np.random.permutation(df_random.loc[indices, 'rating'].to_numpy().copy())
    rows = user_map[train_df.loc[indices, 'user_id']].values
    cols = item_map[train_df.loc[indices, 'item_id']].values
    value_idx = np.column_stack([rows, cols]).reshape(-1, 2)

    M_P, _, _ = convert_to_sparse_matrix(df_random)
    M_P = M_P.astype('float32').tolil()

    nz_r, nz_c = M.nonzero()
    nonzero_indices = np.column_stack([nz_r, nz_c])
    num_struct = int((1.0 - alpha) * p * len(nonzero_indices))
    sel = np.random.choice(nonzero_indices.shape[0], num_struct, replace=False)
    removed = nonzero_indices[sel]
    itr = sample_zero_forever(M)
    added = np.array([next(itr) for _ in range(num_struct)]).reshape(-1, 2)
    for (r0, c0), (r1, c1) in zip(removed, added):
        M_P[r1, c1] = M[r0, c0]
        M_P[r0, c0] = 0
    M_P = M_P.tocsr()
    M_P.eliminate_zeros()

    perturbed = np.concatenate([value_idx, added, removed], axis=0).astype(int)
    return M_P, perturbed


# =============================================================================
# ONE RUN
# =============================================================================

def entry_rmse(M, U, s, Vt, idx):
    true = np.asarray(M[idx[:, 0], idx[:, 1]]).ravel()
    pred = np.einsum('ij,j,ji->i', U[idx[:, 0], :], s, Vt[:, idx[:, 1]])
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def single_run(train_df, M, user_map, item_map, exact_cache, p, alpha, k, seed):
    """All measurements for one (p, alpha, k, seed)."""
    k = min(k, int(min(M.shape) / 4))
    is_binary = len(np.unique(M.data)) <= 1
    alpha_eff = 0.0 if is_binary else alpha   # same rule as the original module

    np.random.seed(seed)
    M_P, perturbed = perturb(train_df, M, user_map, item_map, p, alpha_eff)

    # --- exact spectrum of M (ground truth; cached per k) ------------------
    if k not in exact_cache:
        t0 = time.perf_counter()
        U_M, s_M, Vt_M = svds(M, k=k)
        exact_cache[k] = (U_M, s_M, Vt_M, time.perf_counter() - t0)
    U_M, s_M, Vt_M, t_svd_M = exact_cache[k]

    # --- method under test (the repo implementation) -----------------------
    t0 = time.perf_counter()
    (U, s_tilde, Vt), Sigma, _ = compute_perturbation_impact(M, M_P, k)
    t_total = time.perf_counter() - t0
    s_P = Sigma.diagonal()

    # cost of the correction alone: the two sparse x dense products
    t0 = time.perf_counter()
    A, B = M @ Vt.T, M_P @ Vt.T
    _ = np.einsum('ij,ij->j', A, A) - np.einsum('ij,ij->j', B, B)
    t_corr = time.perf_counter() - t0

    # --- spectra, sorted (as in the d_spec implementation) -----------------
    a, b, c = np.sort(s_M), np.sort(s_P), np.sort(s_tilde)
    rel_unc = np.abs(b - a) / a
    rel_cor = np.abs(c - a) / a
    bias_cor = (c - a) / a                      # signed: negative = underestimate
    top = max(1, k // 10)                       # the `top` largest singular values

    # --- entry-space effect of the approximation ---------------------------
    # same singular vectors, exact singular values of M matched by rank order
    order = np.argsort(s_P)
    s_exact_matched = np.empty_like(s_P)
    s_exact_matched[order] = a
    rmse_tilde = entry_rmse(M, U, s_tilde, Vt, perturbed)
    rmse_exact_sigma = entry_rmse(M, U, s_exact_matched, Vt, perturbed)
    rmse_svd = entry_rmse(M, U_M, s_M, Vt_M, perturbed)

    # --- fixed-singular-vector assumption (Delta U ~ 0, Delta V ~ 0) ---------
    # (a) principal angles between the top-k subspaces of M^P and M
    sin_theta = np.sin(subspace_angles(Vt.T, Vt_M.T))        # right vectors
    sin_theta_u = np.sin(subspace_angles(U, U_M))            # left vectors
    # (b) per-vector alignment, components matched by rank (largest first)
    oP, oM = np.argsort(-s_P), np.argsort(-s_M)
    align_v = np.abs(np.einsum('ij,ij->i', Vt[oP], Vt_M[oM]))
    align_u = np.abs(np.einsum('ij,ij->j', U[:, oP], U_M[:, oM]))
    # (c) M in the basis of M^P: B = U^T M V is diagonal iff the assumption holds
    B = U.T @ (M @ Vt.T)
    offdiag_share = np.linalg.norm(B - np.diag(np.diag(B))) / np.linalg.norm(B)

    components = pd.DataFrame({
        'rank': np.arange(1, k + 1), 'sigma_M': s_M[oM], 'sigma_MP': s_P[oP],
        'sigma_tilde': s_tilde[oP], 'align_v': align_v, 'align_u': align_u,
    })

    return {
        'sin_theta_u_mean': sin_theta_u.mean(), 'sin_theta_u_max': sin_theta_u.max(),
        'align_v_mean': align_v.mean(), 'align_u_mean': align_u.mean(),
        'align_v_top': align_v[:top].mean(), 'align_u_top': align_u[:top].mean(),
        'align_v_rest': align_v[top:].mean() if k > top else np.nan,
        'align_u_rest': align_u[top:].mean() if k > top else np.nan,
        'offdiag_share': offdiag_share,
        'p': p, 'alpha': alpha, 'alpha_effective': alpha_eff, 'k': k, 'seed': seed,
        'rel_err_uncorrected_mean': rel_unc.mean(), 'rel_err_uncorrected_max': rel_unc.max(),
        'rel_err_corrected_mean': rel_cor.mean(), 'rel_err_corrected_max': rel_cor.max(),
        'rel_bias_corrected_mean': bias_cor.mean(),
        'rel_err_uncorrected_top': rel_unc[-top:].mean(), 'rel_err_corrected_top': rel_cor[-top:].mean(),
        'rel_err_uncorrected_rest': rel_unc[:-top].mean() if k > top else np.nan,
        'rel_err_corrected_rest': rel_cor[:-top].mean() if k > top else np.nan,
        'd_spec': np.mean(np.abs(c - b)),
        'd_spec_exact': np.mean(np.abs(a - b)),
        'rmse_tilde': rmse_tilde, 'rmse_exact_sigma': rmse_exact_sigma, 'rmse_svd': rmse_svd,
        'rmse_sc': rmse_tilde / rmse_svd, 'rmse_sc_exact_sigma': rmse_exact_sigma / rmse_svd,
        'sin_theta_mean': sin_theta.mean(), 'sin_theta_max': sin_theta.max(),
        'time_method_total_s': t_total, 'time_correction_s': t_corr, 'time_svd_M_s': t_svd_M,
    }, components


def configurations(quick=False):
    """Default configuration plus one-at-a-time sweeps over p, alpha and k."""
    p0, a0, k0 = CONFIG['p'], CONFIG['alpha'], CONFIG['n_components']
    cfgs = [('default', p0, a0, k0)]
    cfgs += [('p', p, a0, k0) for p in CONFIG['p_values'] if p != p0]
    cfgs += [('alpha', p0, a, k0) for a in CONFIG['alpha_values'] if a != a0]
    cfgs += [('k', p0, a0, k) for k in CONFIG['k_values'] if k != k0]
    if quick:
        cfgs = [c for c in cfgs if c[0] in ('default', 'p')][:4]
    return cfgs


def run_dataset(name, kind, df, seeds, quick):
    M, user_map, item_map = convert_to_sparse_matrix(df)
    M = M.astype('float32')
    n, m = M.shape
    print(f"  {name}: {n:,} users x {m:,} items, {M.nnz:,} interactions")
    exact_cache, rows, comps = {}, [], []
    for sweep, p, alpha, k in configurations(quick):
        for seed in seeds:
            r, c = single_run(df, M, user_map, item_map, exact_cache, p, alpha, k, seed)
            r.update({'dataset': name, 'kind': kind, 'sweep': sweep,
                      'n_users': n, 'n_items': m, 'nnz': M.nnz})
            rows.append(r)
            if sweep == 'default':
                c.insert(0, 'seed', seed); c.insert(0, 'kind', kind); c.insert(0, 'dataset', name)
                comps.append(c)
        last = pd.DataFrame(rows[-len(seeds):])
        print(f"    [{sweep:7s}] p={p:<5} alpha={alpha:<4} k={k:<4} "
              f"err uncorrected {100 * last.rel_err_uncorrected_mean.mean():6.3f}%  "
              f"corrected {100 * last.rel_err_corrected_mean.mean():6.3f}%  | "
              f"sin(theta) V {last.sin_theta_mean.mean():.3f} U {last.sin_theta_u_mean.mean():.3f}  "
              f"off-diag {100 * last.offdiag_share.mean():.2f}%", flush=True)
    return rows, comps


# =============================================================================
# TABLES AND FIGURES
# =============================================================================

def expand_sweeps(df):
    """The default run belongs to every sweep (it is the shared centre point)."""
    out = [df]
    for s in ('p', 'alpha', 'k'):
        d = df[df.sweep == 'default'].copy()
        d['sweep'] = s
        out.append(d)
    return pd.concat(out, ignore_index=True)


def summarise(df):
    keys = ['dataset', 'kind', 'sweep', 'p', 'alpha', 'k', 'n_users', 'n_items', 'nnz']
    return df.groupby(keys, as_index=False, sort=False).mean(numeric_only=True).drop(columns=['seed'])


def tex_escape(s):
    return str(s).replace('_', r'\_')


def write_table(summary, path):
    """Per-dataset test of the fixed-singular-vector assumption (default configuration)."""
    d = summary[summary.sweep == 'default'].sort_values(['kind', 'dataset'])
    lines = [
        r'% Generated by approximation_check.py -- do not edit by hand',
        r'\begin{tabular}{lrrrrrrrrr}',
        r'\toprule',
        r' & & & \multicolumn{2}{c}{$\overline{\sin\theta}$} & '
        r'\multicolumn{2}{c}{Alignment $|v_i^\top v_i^P|$} & & & \\',
        r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
        r'Dataset & $n$ & $m$ & $V$ & $U$ & leading & rest & Off-diag.\ (\%) & '
        r'$d_{\text{spec}}$ & Time ratio \\',
        r'\midrule',
    ]
    for kind, block in d.groupby('kind', sort=False):
        for _, r in block.iterrows():
            ratio = r.time_correction_s / r.time_svd_M_s
            lines.append(
                f"{tex_escape(r.dataset)} & {int(r.n_users):,} & {int(r.n_items):,} & "
                f"{r.sin_theta_mean:.3f} & {r.sin_theta_u_mean:.3f} & "
                f"{r.align_v_top:.3f} & {r.align_v_rest:.3f} & {100 * r.offdiag_share:.2f} & "
                f"{r.d_spec:.3f} & {ratio:.3f} \\\\".replace(',', '{,}'))
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines.append(r'\end{tabular}')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def setup_style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
        'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
        'axes.axisbelow': True, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.bbox': 'tight', 'savefig.dpi': 300,
    })
    return plt


def save(fig, plots_dir, stem):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(plots_dir, f'{stem}.{ext}'))
    print(f"  wrote {plots_dir}{stem}.pdf/.png")


def plot_sweeps(summary, plots_dir):
    """Relative error of the spectrum vs p, alpha and k: thin line per dataset, bold median."""
    plt = setup_style()
    s = expand_sweeps(summary)
    panels = [('p', 'p', 'Perturbation fraction $p$'),
              ('alpha', 'alpha', r'Value-perturbation ratio $\alpha$'),
              ('k', 'k', 'Rank $k$')]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    series = [('rel_err_uncorrected_mean', COLOR_UNCORRECTED, 's', '--', r'Uncorrected, $\sigma(M^P)$'),
              ('rel_err_corrected_mean', COLOR_CORRECTED, 'o', '-', r'Corrected, $\tilde\sigma$')]
    for ax, (sweep, xcol, xlabel) in zip(axes, panels):
        d = s[s.sweep == sweep]
        for col, color, marker, ls, label in series:
            for _, g in d.groupby('dataset'):
                g = g.sort_values(xcol)
                ax.plot(g[xcol], 100 * g[col], color=color, lw=0.6, alpha=0.3, ls=ls)
            med = d.groupby(xcol)[col].median()
            ax.plot(med.index, 100 * med.values, color=color, lw=2, ls=ls,
                    marker=marker, ms=5, label=f'{label} (median)')
        ax.set_yscale('log')
        ax.set_xlabel(xlabel)
        if sweep == 'k':
            ax.set_xticks(sorted(d[xcol].unique()))
    axes[0].set_ylabel(r'Mean relative error vs. $\sigma(M)$ (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, plots_dir, 'approximation_error_sweeps')
    plt.close(fig)


def plot_fixed_vector_sweeps(summary, plots_dir):
    """Fixed-vector assumption vs p, alpha and k: thin line per dataset, bold median."""
    plt = setup_style()
    s = expand_sweeps(summary)
    panels = [('p', 'p', 'Perturbation fraction $p$'),
              ('alpha', 'alpha', r'Value-perturbation ratio $\alpha$'),
              ('k', 'k', 'Rank $k$')]
    series = [('sin_theta_mean', COLOR_CORRECTED, 'o', '-', r'$\overline{\sin\theta}$, right vectors $V$'),
              ('sin_theta_u_mean', COLOR_UNCORRECTED, 's', '--', r'$\overline{\sin\theta}$, left vectors $U$'),
              ('offdiag_share', COLOR_THIRD, '^', '-.', r'Off-diagonal share of $U^\top M V$')]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, (sweep, xcol, xlabel) in zip(axes, panels):
        d = s[s.sweep == sweep]
        for col, color, marker, ls, label in series:
            for _, g in d.groupby('dataset'):
                g = g.sort_values(xcol)
                ax.plot(g[xcol], g[col], color=color, lw=0.6, alpha=0.3, ls=ls)
            med = d.groupby(xcol)[col].median()
            ax.plot(med.index, med.values, color=color, lw=2, ls=ls, marker=marker, ms=5,
                    label=f'{label} (median)')
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 1)
        if sweep == 'k':
            ax.set_xticks(sorted(d[xcol].unique()))
    axes[0].set_ylabel('0 = assumption holds exactly')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, plots_dir, 'approximation_fixed_vectors_sweeps')
    plt.close(fig)


def plot_alignment(components, plots_dir):
    """Per-vector alignment between M and M^P by component rank (default configuration)."""
    plt = setup_style()
    c = components.groupby(['dataset', 'rank'], as_index=False)[['align_v', 'align_u']].mean()
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    for col, color, ls, label in [('align_v', COLOR_CORRECTED, '-', 'Right vectors $V$'),
                                  ('align_u', COLOR_UNCORRECTED, '--', 'Left vectors $U$')]:
        for _, g in c.groupby('dataset'):
            ax.plot(g['rank'], g[col], color=color, lw=0.6, alpha=0.3, ls=ls)
        med = c.groupby('rank')[col].median()
        ax.plot(med.index, med.values, color=color, lw=2, ls=ls, label=f'{label} (median)')
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('Component rank $i$ (1 = largest singular value)')
    ax.set_ylabel(r'Alignment $|v_i(M)^\top v_i(M^P)|$')
    ax.legend(frameon=False, loc='upper right')
    fig.tight_layout()
    save(fig, plots_dir, 'approximation_alignment_by_rank')
    plt.close(fig)


def plot_dspec(summary, plots_dir):
    """d_spec (approximate) against the exact spectral shift, default configuration."""
    plt = setup_style()
    d = summary[summary.sweep == 'default']
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    for kind, marker, label in [('real', 'o', 'Real datasets'), ('synthetic', '^', 'Synthetic')]:
        g = d[d.kind == kind]
        if len(g):
            ax.scatter(g.d_spec_exact, g.d_spec, s=36, marker=marker, color=COLOR_CORRECTED,
                       edgecolor='white', linewidth=0.8, label=label, zorder=3)
    lo = min(d.d_spec_exact.min(), d.d_spec.min()) * 0.8
    hi = max(d.d_spec_exact.max(), d.d_spec.max()) * 1.25
    ax.plot([lo, hi], [lo, hi], color=COLOR_NEUTRAL, lw=1, ls=':', label='$y=x$', zorder=1)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'Exact shift, mean$|\sigma_i(M)-\sigma_i(M^P)|$')
    ax.set_ylabel(r'$d_{\mathrm{spec}}$ (first-order estimate)')
    title = ''
    if len(d) >= 3:
        rho, _ = spearmanr(d.d_spec_exact, d.d_spec)
        title = rf'Spearman $\rho$ = {rho:.3f} ($n$ = {len(d)})'
    ax.set_title(title, loc='left')
    ax.legend(frameon=False, loc='lower right')
    fig.tight_layout()
    save(fig, plots_dir, 'approximation_dspec_vs_exact')
    plt.close(fig)


def plot_cost(summary, plots_dir):
    """Time of the correction against the time of an exact rank-k SVD of M."""
    plt = setup_style()
    d = summary[summary.sweep == 'default']
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    ax.scatter(d.time_svd_M_s, d.time_correction_s, s=36, color=COLOR_CORRECTED,
               edgecolor='white', linewidth=0.8, zorder=3)
    lo = min(d.time_correction_s.min(), d.time_svd_M_s.min()) * 0.5
    hi = max(d.time_correction_s.max(), d.time_svd_M_s.max()) * 2
    ax.plot([lo, hi], [lo, hi], color=COLOR_NEUTRAL, lw=1, ls=':', label='equal cost')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'Exact rank-$k$ SVD of $M$ (s)')
    ax.set_ylabel('Spectral correction (s)')
    ax.set_title(f'Median ratio {np.median(d.time_correction_s / d.time_svd_M_s):.3f}', loc='left')
    ax.legend(frameon=False, loc='upper left')
    fig.tight_layout()
    save(fig, plots_dir, 'approximation_cost')
    plt.close(fig)


def report(df, components=None):
    """Write summary CSV, LaTeX table, figures; print headline numbers."""
    res, plots = CONFIG['results_dir'], CONFIG['plots_dir']
    summary = summarise(df)
    summary.to_csv(os.path.join(res, 'approximation_check_summary.csv'), index=False)
    write_table(summary, os.path.join(res, 'approximation_check_table.tex'))
    print(f"  wrote {res}approximation_check_summary.csv and approximation_check_table.tex")
    plot_fixed_vector_sweeps(summary, plots)
    if components is not None and len(components):
        plot_alignment(components, plots)
    plot_sweeps(summary, plots)
    plot_dspec(summary, plots)
    plot_cost(summary, plots)

    d = summary[summary.sweep == 'default']
    print("\nHeadline (default configuration, mean over seeds):")
    print(f"  datasets: {len(d)} ({(d.kind == 'real').sum()} real, {(d.kind == 'synthetic').sum()} synthetic)")
    print(f"  sin(theta): V median {d.sin_theta_mean.median():.3f} (max {d.sin_theta_mean.max():.3f}), "
          f"U median {d.sin_theta_u_mean.median():.3f} (max {d.sin_theta_u_mean.max():.3f})")
    print(f"  alignment |v_i.v_i^P|: leading median {d.align_v_top.median():.3f}, "
          f"rest median {d.align_v_rest.median():.3f}")
    print(f"  off-diagonal share of U^T M V: median {100 * d.offdiag_share.median():.2f}%, "
          f"max {100 * d.offdiag_share.max():.2f}%")
    print(f"  relative error, uncorrected: median {100 * d.rel_err_uncorrected_mean.median():.3f}%, "
          f"max {100 * d.rel_err_uncorrected_mean.max():.3f}%")
    print(f"  relative error, corrected:   median {100 * d.rel_err_corrected_mean.median():.3f}%, "
          f"max {100 * d.rel_err_corrected_mean.max():.3f}%")
    if len(d) >= 3:
        print(f"  Spearman sin(theta) V vs RMSE_SC: {spearmanr(d.sin_theta_mean, d.rmse_sc)[0]:.3f}; "
              f"vs d_spec: {spearmanr(d.sin_theta_mean, d.d_spec)[0]:.3f}")
        print(f"  Spearman d_spec vs exact shift: {spearmanr(d.d_spec, d.d_spec_exact)[0]:.3f}")
        print(f"  Spearman RMSE_SC (sigma_tilde) vs RMSE_SC (exact sigma): "
              f"{spearmanr(d.rmse_sc, d.rmse_sc_exact_sigma)[0]:.3f}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets', nargs='*', default=None, help='dataset names (default: CONFIG list)')
    ap.add_argument('--data-path', default=CONFIG['data_path'])
    ap.add_argument('--preprocess', choices=['balanced', 'random', 'none'], default='balanced')
    ap.add_argument('--no-synthetic', action='store_true')
    ap.add_argument('--seeds', nargs='*', type=int, default=CONFIG['seeds'])
    ap.add_argument('--quick', action='store_true', help='smoke test: fewer configurations, one seed')
    ap.add_argument('--plot-only', action='store_true', help='rebuild tables and figures from the CSV')
    args = ap.parse_args()

    for d in (CONFIG['results_dir'], CONFIG['plots_dir']):
        os.makedirs(d, exist_ok=True)
    csv_path = os.path.join(CONFIG['results_dir'], 'approximation_check.csv')

    comp_path = os.path.join(CONFIG['results_dir'], 'approximation_check_components.csv')

    if args.plot_only:
        report(pd.read_csv(csv_path), pd.read_csv(comp_path) if os.path.exists(comp_path) else None)
        return

    seeds = args.seeds[:1] if args.quick else args.seeds
    rows, comps = [], []

    def add(result):
        rows.extend(result[0]); comps.extend(result[1])
        pd.DataFrame(rows).to_csv(csv_path, index=False)          # checkpoint after every dataset
        pd.concat(comps, ignore_index=True).to_csv(comp_path, index=False)

    for name in (args.datasets if args.datasets is not None else CONFIG['datasets']):
        try:
            df = load_inter_file(name, args.data_path)
        except FileNotFoundError as e:
            print(f"  skipping {name}: file not found ({e})")
            continue
        df = preprocess(df, args.preprocess)
        n_u, n_i = df['user_id'].nunique(), df['item_id'].nunique()
        if int(min(n_u, n_i) / 4) < 1:     # single_run caps k at min(shape)/4
            print(f"  skipping {name}: too small after preprocessing "
                  f"({n_u} users x {n_i} items, {len(df)} interactions; rank cap k = 0)")
            continue
        add(run_dataset(name, 'real', df, seeds, args.quick))

    if not args.no_synthetic:
        for noise in CONFIG['synthetic']['noise_levels']:
            name = 'synthetic_random' if noise is None else f'synthetic_noise_{noise}'
            add(run_dataset(name, 'synthetic', make_synthetic(noise), seeds, args.quick))

    if not rows:
        raise SystemExit('No dataset could be loaded.')
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"\n  wrote {csv_path} ({len(df)} runs)")
    report(df, pd.concat(comps, ignore_index=True))


if __name__ == '__main__':
    main()
