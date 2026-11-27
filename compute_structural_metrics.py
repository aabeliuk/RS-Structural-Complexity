"""
Compute structural metrics (sparsity, effective rank, analytical structural
perturbation v2) for all datasets.

Metrics are computed on the 80% temporal sample of the training split —
exactly the same data slice used by run_experiments.py at sampling_rate=80
with strategy='temporal'.

Pipeline per dataset:
  1. load_inter_file  (same as run_experiments.py)
  2. preprocess_data_balanced  (same CONFIG params)
  3. compute_difficult_ratings  (loads/creates the cache used by experiments)
  4. stratified_per_user_sample  (strategy='temporal', sampling_rate=80)
  5. compute sparsity, effective rank, analytical_structural_perturbation_v2
"""

import time
import numpy as np
import pandas as pd
import warnings
from scipy.sparse.linalg import svds
from scipy.stats import entropy

from run_experiments import (
    CONFIG,
    load_inter_file,
    preprocess_data_balanced,
    compute_difficult_ratings,
    stratified_per_user_sample,
)
from structural_perturbation import (
    convert_to_sparse_matrix,
    analytical_structural_perturbation_v2,
)

warnings.filterwarnings("ignore")

# Sampling settings
SAMPLING_RATE = 80          # percent
SAMPLING_STRATEGY = "temporal"

# Parameters for analytical_structural_perturbation_v2
PERTURBATION_P = 0.1
PERTURBATION_ITERATIONS = 3
PERTURBATION_COMPONENTS = 100
PERTURBATION_ALPHA = 0.7

CONFIG["min_ratings"] = 4
CONFIG["min_total_ratings_per_user"] = 4
CONFIG["min_items"] = 10

def compute_effective_rank(M, n_components=None):
    """
    Effective rank via entropy of the normalised singular value distribution.
    Roy & Vetterli (2007): effective_rank = exp(H(p))
    """
    n_components = n_components or min(200, min(M.shape) - 1)
    n_components = min(n_components, min(M.shape) - 1)
    sigma = svds(M.astype("float32"), k=n_components, return_singular_vectors=False)
    sigma = sigma[sigma > 0]
    p = sigma / sigma.sum()
    return float(np.exp(entropy(p)))


def compute_sparsity(M):
    n_users, n_items = M.shape
    return 1.0 - M.nnz / (n_users * n_items)


def main():
    np.random.seed(CONFIG["random_seed"])

    rows = []

    for dataset_name in CONFIG["datasets"]:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*60}")

        # ── 1. Load ──────────────────────────────────────────────────
        try:
            df = load_inter_file(dataset_name)
        except FileNotFoundError as e:
            print(f"  SKIP — {e}")
            continue

        # ── 2. Preprocess (balanced sampling) ────────────────────────
        df = preprocess_data_balanced(
            df,
            target_interactions=CONFIG["target_interactions"],
            min_r=CONFIG["min_ratings"],
            min_total_ratings=CONFIG["min_total_ratings_per_user"],
            min_items=CONFIG["min_items"],
        )

        # ── 3. Load / compute difficulty cache (includes temporal order) ──
        difficult_data = compute_difficult_ratings(df, dataset_name)
        global_train_df = difficult_data["global_train_df"]
        per_user_difficulty = difficult_data["per_user_difficulty"]

        # ── 4. Draw the 80% temporal sample ──────────────────────────
        sample_df = stratified_per_user_sample(
            global_train_df,
            per_user_difficulty,
            sampling_rate=SAMPLING_RATE,
            strategy=SAMPLING_STRATEGY,
        )

        n_users = sample_df["user_id"].nunique()
        n_items = sample_df["item_id"].nunique()
        n_interactions = len(sample_df)
        avg_per_user = n_interactions / n_users
        avg_per_item = n_interactions / n_items

        print(f"  Sample ({SAMPLING_RATE}% temporal):")
        print(f"    Users:        {n_users:,}")
        print(f"    Items:        {n_items:,}")
        print(f"    Interactions: {n_interactions:,}")
        print(f"    Avg/user:     {avg_per_user:.2f}")
        print(f"    Avg/item:     {avg_per_item:.2f}")

        # ── 5a. Sparsity & effective rank ─────────────────────────────
        M, _, _ = convert_to_sparse_matrix(sample_df)
        sparsity = compute_sparsity(M)
        density = 1.0 - sparsity
        eff_rank = compute_effective_rank(M)

        print(f"    Sparsity:     {sparsity:.6f}")
        print(f"    Density:      {density:.6f}")
        print(f"    Eff. rank:    {eff_rank:.2f}")

        # ── 5b. Analytical structural perturbation ────────────────────
        print(f"  Computing analytical structural perturbation...")
        t0 = time.time()
        rmse, std_rmse, s_dist, std_s_dist, rmse_svd, std_rmse_svd = (
            analytical_structural_perturbation_v2(
                sample_df,
                p=PERTURBATION_P,
                n_iterations=PERTURBATION_ITERATIONS,
                n_components=PERTURBATION_COMPONENTS,
                alpha=PERTURBATION_ALPHA,
            )
        )
        elapsed = time.time() - t0
        print(f"    RMSE:         {rmse/rmse_svd:.6f}")
        print(f"    Spectral dist:{s_dist:.6f} ± {std_s_dist:.6f}")
        print(f"    RMSE SVD:     {rmse_svd:.6f} ± {std_rmse_svd:.6f}")
        print(f"    (computed in {elapsed:.1f}s)")

        rows.append(
            {
                "dataset": dataset_name,
                "sampling_rate": SAMPLING_RATE,
                "strategy": SAMPLING_STRATEGY,
                "n_users": n_users,
                "n_items": n_items,
                "n_interactions": n_interactions,
                "avg_interactions_per_user": avg_per_user,
                "avg_interactions_per_item": avg_per_item,
                "sparsity": sparsity,
                "density": density,
                "effective_rank": eff_rank,
                "perturbation_rmse": rmse/rmse_svd,
                "perturbation_spectral_dist": s_dist
            }
        )

    results = pd.DataFrame(rows)
    out_path = "results/structural_metrics.csv"
    results.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
