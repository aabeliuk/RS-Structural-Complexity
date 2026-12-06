"""
Multi-Dataset RS Experiment Script with Relative Performance Analysis

This script runs comprehensive experiments comparing different sampling techniques
(difficult, random, inverted-difficult) across multiple datasets and RS algorithms.
It computes Relative Performance Analysis (RPA) to measure performance loss/gain
compared to 100% sampling baseline.

Date: 2025-12-11
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import csr_matrix
import os
import pickle
import warnings
from datetime import datetime
import torch
import gc

# Import RecBole libraries
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import init_seed, init_logger, get_model, get_trainer
from recbole.data.interaction import Interaction
from recbole.data.dataloader.general_dataloader import FullSortEvalDataLoader

# Import structural perturbation functions
from structural_perturbation import (
    sample_zero_forever,
    convert_to_sparse_matrix,
    compute_perturbation_impact
)

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    # Datasets to process
    'datasets': [
        # 'Amazon_Health_and_Personal_Care',
        'Amazon_Grocery_and_Gourmet_Food',
        'book-crossing',
        'lastfm',
        'ModCloth',
        'pinterest',
        'RateBeer',
        'steam',
        'yelp2022',
        # 'jester',
        'Behance',
        'mind',
        'ml-1m', #movielens
        'Food',
        'Twitch-100k',
        'epinions',
        'anime',
        'RentTheRunway',
        'BeerAdvocate',
        'yahoo-music',
        # 'DianPing',
        # 'KDD2010-algebra2006_2007',
        'Amazon_Books',
        'Amazon_Movies_and_TV',
        # 'Amazon_Digital_Music',
        'GoodReads',
        'douban',
        'netflix'
        
    ],

    # RS Algorithms to test
    'algorithms': ['LightGCN', 'BPR', 'NeuMF', 'EASE', 'MultiDAE'],
    # 'algorithms': ['MultiDAE'],

    # Sampling rates to test (%)
    'sampling_rates': [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],

    # Sampling strategies
    'strategies': ['difficult', 'random', 'difficult_inverse', 'temporal'],

    # Experiment parameters
    'min_ratings': 5,        # Minimum ratings per user/item
    'min_total_ratings_per_user': 11,  # Minimum total interactions per user (for stratified sampling)
    'max_users': 100000,     # Maximum users to keep
    'max_items': 100000,     # Maximum items to keep
    'target_interactions': 100000, # Target interactions for balanced sampling
    'min_items': 500,             # Minimum items to keep (prevents degenerate dense matrices)
    'n_partitions': 10,      # Partitions for perturbation analysis (p = 1 / n_partitions)
    'alpha': 0.7,            # Share of each partition perturbed by value shuffling; the rest
                             # (1 - alpha) is relocated to empty cells. Forced to 0 for
                             # binary/implicit data, where shuffling equal values does nothing.
    'n_components': 50,     # SVD components for perturbation
    'eval_k': 10,            # Top-K for evaluation metrics
    'random_seed': 42,       # Random seed for reproducibility

    # RecBole training parameters
    'epochs': 50,
    'train_batch_size': 2048,
    'eval_batch_size': 4096,
    'learning_rate': 0.001,
    'embedding_size': 64,

    # Output directories
    'results_dir': 'results/',
    'plots_dir': 'plots/',
    'cache_dir': 'cache/',
}


# =============================================================================
# HELPER FUNCTIONS (from notebook)
# =============================================================================

def setup_directories():
    """Create output directories if they don't exist."""
    for dir_path in [CONFIG['results_dir'], CONFIG['plots_dir'], CONFIG['cache_dir']]:
        os.makedirs(dir_path, exist_ok=True)
    print("Output directories created/verified.")


def preprocess_data(df, min_r=10, max_n=100000, min_total_ratings=3):
    """
    Preprocess dataset by filtering and subsampling users and items.

    Parameters:
    -----------
    df : pd.DataFrame
        Raw dataset with columns: user_id, item_id, rating, timestamp
    min_r : int
        Minimum number of ratings per user/item
    max_n : int
        Maximum number of users/items to keep
    min_total_ratings : int
        Minimum total interactions per user (for stratified per-user sampling)

    Returns:
    --------
    pd.DataFrame : Filtered dataset
    """
    if 'timestamp' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

    # Sort by user_id and timestamp
    sort_cols = ['user_id']
    if 'timestamp' in df.columns:
        sort_cols.append('timestamp')
    df = df.sort_values(by=sort_cols)

    # Filter users with minimum ratings (ensure compatibility with stratified sampling)
    user_ratings_count = df['user_id'].value_counts()
    min_required = max(min_r, min_total_ratings)
    valid_users = user_ratings_count[user_ratings_count >= min_required].index
    df_filtered = df[df['user_id'].isin(valid_users)]

    # Filter items with minimum ratings
    item_ratings_count = df_filtered['item_id'].value_counts()
    valid_items = item_ratings_count[item_ratings_count >= min_r].index
    df_filtered = df_filtered[df_filtered['item_id'].isin(valid_items)]

    # Sample users if too many
    n_users = len(valid_users)
    if n_users > max_n:
        sampled_users = np.random.choice(valid_users, size=max_n, replace=False)
        df_filtered = df_filtered[df_filtered['user_id'].isin(sampled_users)]

    # Sample items if too many
    n_items = len(valid_items)
    if n_items > max_n:
        sampled_items = np.random.choice(valid_items, size=max_n, replace=False)
        df_filtered = df_filtered[df_filtered['item_id'].isin(sampled_items)]

    return df_filtered


def preprocess_data_balanced(df, target_interactions=100000, min_r=10, min_total_ratings=10,
                             min_items=500):
    """
    Preprocess dataset using balanced sampling that preserves statistical properties.

    This function maintains the original dataset's:
    - Average interactions per user
    - Average interactions per item
    - Overall interaction density

    Algorithm:
    1. Calculate original dataset statistics
    2. Infer target numbers of users and items to maintain these statistics
    3. Select most active users (ranked by interaction count)
    4. Select most popular items among those users
    5. Adjust to exact target size by random sampling if needed

    Parameters:
    -----------
    df : pd.DataFrame
        Raw dataset with columns: user_id, item_id, rating, timestamp
    target_interactions : int
        Desired number of interactions in the subsample
    min_r : int
        Minimum number of ratings per user/item to be eligible
    min_total_ratings : int
        Minimum total interactions per user (for stratified per-user sampling)
    min_items : int
        Minimum number of items to keep regardless of the density-based target.
        Prevents degenerate near-dense matrices on datasets with very high
        interactions-per-item (e.g. yahoo-music). Default: 500.

    Returns:
    --------
    pd.DataFrame : Filtered dataset with approximately target_interactions interactions
    """
    if 'timestamp' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

    # Sort by user_id and timestamp
    sort_cols = ['user_id']
    if 'timestamp' in df.columns:
        sort_cols.append('timestamp')
    df = df.sort_values(by=sort_cols)

    # =========================================================================
    # Step 1: Calculate original dataset statistics
    # =========================================================================
    n_total_interactions = len(df)
    n_total_users = df['user_id'].nunique()
    n_total_items = df['item_id'].nunique()

    original_density = n_total_interactions / (n_total_users * n_total_items)

    print(f"  Original dataset statistics:")
    print(f"    Total interactions: {n_total_interactions:,}")
    print(f"    Total users: {n_total_users:,}")
    print(f"    Total items: {n_total_items:,}")
    print(f"    Density: {original_density:.6f}")
    
    
    # =========================================================================
    # Step 2: Filter for minimums FIRST
    # =========================================================================
    user_ratings_count = df['user_id'].value_counts()
    item_ratings_count = df['item_id'].value_counts()

    min_required = max(min_r, min_total_ratings)
    eligible_users = user_ratings_count[user_ratings_count >= min_required]
    eligible_items = item_ratings_count[item_ratings_count >= min_r]

    # Filter to eligible users/items
    df = df[
        df['user_id'].isin(eligible_users.index) & 
        df['item_id'].isin(eligible_items.index)
    ]

    # =========================================================================
    # Step 3: Infer target numbers of users and items
    # =========================================================================
    # Given target_interactions, solve for n_users and n_items such that:
    # - target_interactions / n_users ≈ avg_interactions_per_user
    # - target_interactions / n_items ≈ avg_interactions_per_item
    # - target_interactions / (n_users * n_items) ≈ original_density

    n_total_interactions = len(df)
    n_total_users = df['user_id'].nunique()
    n_total_items = df['item_id'].nunique()

    avg_interactions_per_user = n_total_interactions / n_total_users
    avg_interactions_per_item = n_total_interactions / n_total_items
  
    target_n_users = int(target_interactions / avg_interactions_per_user)
    target_n_items = int(target_interactions / avg_interactions_per_item)

    # Enforce minimum item count to avoid degenerate near-dense matrices
    # (datasets with very high avg interactions/item would otherwise yield
    #  only a handful of items)
    if target_n_items < min_items:
        print(f"  WARNING: density-based target_n_items={target_n_items} is below "
              f"min_items={min_items}. Overriding to {min_items}.")
        target_n_items = min_items

    # Verify density constraint
    estimated_density = target_interactions / (target_n_users * target_n_items)
    density_ratio = estimated_density / original_density

    print(f"  Target subsample plan:")
    print(f"    Target interactions: {target_interactions:,}")
    print(f"    Target users: {target_n_users:,}")
    print(f"    Target items: {target_n_items:,}")
    print(f"    Estimated density: {estimated_density:.6f}")
    print(f"    Density ratio (new/original): {density_ratio:.2f}")

    # =========================================================================
    # Step 4: Select active users
    # =========================================================================

    # Select most active users up to target
    n_users_to_select = min(target_n_users, len(eligible_users))
    selected_users = eligible_users.nlargest(n_users_to_select).index

    print(f"  Selected {n_users_to_select:,} active users (from {len(eligible_users):,} eligible)")

    # Filter to selected users
    df_users = df[df['user_id'].isin(selected_users)]

    # =========================================================================
    # Step 5: Select popular items among selected users
    # =========================================================================
    # Rank items by popularity in the selected user interactions
    item_ratings_count = df_users['item_id'].value_counts()

    # Only consider items with at least minimum interactions
    eligible_items = item_ratings_count[item_ratings_count >= min_r]

    # Select most popular items up to target
    n_items_to_select = min(target_n_items, len(eligible_items))
    selected_items = eligible_items.nlargest(n_items_to_select).index

    print(f"  Selected {n_items_to_select:,} popular items (from {len(eligible_items):,} eligible)")

    # Filter to selected items
    df_filtered = df_users[df_users['item_id'].isin(selected_items)]

    # =========================================================================
    # Step 5: Adjust to exact target size
    # =========================================================================
    n_current_interactions = len(df_filtered)

    if n_current_interactions > target_interactions:
        # Randomly sample down to target
        print(f"  Sampling down from {n_current_interactions:,} to {target_interactions:,} interactions")
        df_filtered = df_filtered.sample(n=target_interactions, random_state=CONFIG['random_seed'])
    elif n_current_interactions < target_interactions:
        # Keep all, report shortfall
        shortfall = target_interactions - n_current_interactions
        print(f"  Shortfall: {shortfall:,} interactions (kept {n_current_interactions:,} of {target_interactions:,})")
    else:
        print(f"  Exact target reached: {n_current_interactions:,} interactions")

    # =========================================================================
    # Final statistics
    # =========================================================================
    final_n_users = df_filtered['user_id'].nunique()
    final_n_items = df_filtered['item_id'].nunique()
    final_n_interactions = len(df_filtered)
    final_density = final_n_interactions / (final_n_users * final_n_items)

    print(f"  Final subsample statistics:")
    print(f"    Interactions: {final_n_interactions:,}")
    print(f"    Users: {final_n_users:,}")
    print(f"    Items: {final_n_items:,}")
    print(f"    Avg interactions per user: {final_n_interactions / final_n_users:.2f}")
    print(f"    Avg interactions per item: {final_n_interactions / final_n_items:.2f}")
    print(f"    Density: {final_density:.6f}")
    print(f"    Density preservation: {(final_density / original_density) * 100:.1f}%")

    return df_filtered


def save_recbole_format(df, dataset_name, output_path='dataset/'):
    """
    Save DataFrame to RecBole's .inter format.

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with columns: user_id, item_id, rating, timestamp
    dataset_name : str
        Name of the dataset
    output_path : str
        Output directory path

    Returns:
    --------
    str : Path to the dataset directory

    Notes:
    ------
    Automatically adds a 'label' column (equal to rating) for context-aware
    models like FM, FFM, DeepFM that require explicit label fields.
    """
    dataset_dir = os.path.join(output_path, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    inter_file = os.path.join(dataset_dir, f'{dataset_name}.inter')

    df_export = df.copy()
    if 'timestamp' in df_export.columns and pd.api.types.is_datetime64_any_dtype(df_export['timestamp']):
        df_export['timestamp'] = df_export['timestamp'].astype('int64') // 10**9

    # Add label column for context-aware models (FM, FFM, DeepFM, etc.)
    # Label is same as rating for recommendation tasks
    df_export['label'] = df_export['rating']

    # FIXED: Don't convert tokens to integers - keep original tokens
    # This ensures token consistency between train and test data
    # RecBole can handle string tokens directly

    with open(inter_file, 'w') as f:
        header_cols = ['user_id:token', 'item_id:token', 'rating:float', 'label:float']
        if 'timestamp' in df_export.columns:
            header_cols.append('timestamp:float')
        f.write('\t'.join(header_cols) + '\n')

    cols_to_write = ['user_id', 'item_id', 'rating', 'label']
    if 'timestamp' in df_export.columns:
        cols_to_write.append('timestamp')

    df_export[cols_to_write].to_csv(inter_file, sep='\t', mode='a', header=False, index=False)
    return dataset_dir


def temporal_holdout_split(df, test_ratio=None, leave_n_out=1):
    """
    Split data into train and test sets based on temporal holdout.

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with user_id, item_id, rating, timestamp
    test_ratio : float, optional
        Ratio of test data per user
    leave_n_out : int, optional
        Number of last interactions per user for test

    Returns:
    --------
    tuple : (train_df, test_df)
    """
    has_timestamp = 'timestamp' in df.columns

    if not has_timestamp:
        print("  Warning: No timestamp column found. Using sequential order for split.")
        df = df.copy()
        df['timestamp'] = range(len(df))

    if test_ratio:
        cutoff_indices = df.groupby('user_id').cumcount() / df.groupby('user_id')['user_id'].transform('count')
        train_df = df[cutoff_indices < (1 - test_ratio)]
        test_df = df[cutoff_indices >= (1 - test_ratio)]
    elif leave_n_out:
        cutoff_indices = df.groupby('user_id').cumcount()
        train_df = df[cutoff_indices < (df.groupby('user_id')['user_id'].transform('count') - leave_n_out)]
        test_df = df[cutoff_indices >= (df.groupby('user_id')['user_id'].transform('count') - leave_n_out)]
    else:
        raise ValueError("Either test_ratio or leave_n_out must be provided.")

    if not has_timestamp:
        train_df = train_df.drop(columns=['timestamp'])
        test_df = test_df.drop(columns=['timestamp'])

    return train_df, test_df





def build_test_dataloader_from_df(test_df, dataset, config):
    """
    Convert a test pandas DF to RecBole Interaction format
    and wrap it into a FullSortEvalDataLoader.
    """

    # Map raw tokens → dataset's internal numeric IDs
    uid_map = dataset.field2id_token['user_id']
    iid_map = dataset.field2id_token['item_id']

    # FIXED: Don't filter again - test_df is already filtered in run_single_experiment
    # Just map the tokens to IDs
    df = test_df.copy()

    # Handle both dict and array-like mappings
    if isinstance(uid_map, dict):
        df['user_id'] = df['user_id'].map(uid_map)
        df['item_id'] = df['item_id'].map(iid_map)
    else:
        # If it's an array/Series, create proper mapping
        uid_to_id = {token: idx for idx, token in enumerate(uid_map) if token is not None}
        iid_to_id = {token: idx for idx, token in enumerate(iid_map) if token is not None}

        df['user_id'] = df['user_id'].map(uid_to_id)
        df['item_id'] = df['item_id'].map(iid_to_id)

    # Drop any rows with unmappable tokens (NaN values)
    df = df.dropna(subset=['user_id', 'item_id'])

    # Convert to integer type (RecBole expects int, not float)
    df['user_id'] = df['user_id'].astype(int)
    df['item_id'] = df['item_id'].astype(int)

    if len(df) == 0:
        raise ValueError(
            f"No test samples remain after token mapping! "
            f"Input had {len(test_df)} samples. "
            f"All tokens failed to map - this suggests a data format issue."
        )

    # Create RecBole Interaction object with dataset context
    # Create interaction dict with proper field names
    interaction_dict = {
        config['USER_ID_FIELD']: torch.tensor(df['user_id'].values, dtype=torch.long),
        config['ITEM_ID_FIELD']: torch.tensor(df['item_id'].values, dtype=torch.long)
    }

    interaction = Interaction(interaction_dict)

    # Manually set required attributes for FullSortEvalDataLoader
    # used_ids tracks which items each user has interacted with (from training data)
    interaction.used_ids = {}

    # Build FullSortEvalDataLoader
    test_loader = FullSortEvalDataLoader(
        config,
        dataset,
        interaction,
        shuffle=False
    )

    return test_loader


EASE_REG_WEIGHTS = [50, 250, 1000]
# Full-ranking evaluation batches eval_batch_size // n_items users. With the old fixed
# eval_batch_size of 4096 and catalogs above 4096 items that is one user per batch, which
# made validation ~90% of training time. Batch EVAL_USERS_PER_BATCH users instead; every
# run re-evaluates the test set with the old setting and checks the metrics are identical.
EVAL_USERS_PER_BATCH = 256
# Models without full_sort_predict (e.g. NeuMF) score every user x item pair of a batch:
# cap the pairs per batch (256 users x 29k items ran out of GPU memory).
EVAL_MAX_PAIRS_PER_BATCH = 2_000_000
EVAL_CHECK_TOLERANCE = 1e-3
REFERENCE_EVAL_BATCH_SIZE = 4096


def eval_catalog(catalog_df, global_test_df, valid_df=None):
    """
    Item catalog and evaluable test rows, fixed for a dataset (independent of the sample).

    catalog = every item of the full training set plus items that occur only in the
    validation or test set (so that every held-out row can be scored). A user whose
    training + validation + test items cover the whole catalog cannot be ranked by RecBole
    (no negative left); such users are dropped here, once, from the validation and test
    sets used by every strategy and rate.
    Returns (catalog_items, test_df, valid_df, n_users_dropped).
    """
    if valid_df is None:
        valid_df = global_test_df.iloc[:0]
    items, full_users = catalog_and_full_users(catalog_df, global_test_df, valid_df)
    test = global_test_df[~global_test_df['user_id'].isin(full_users)]
    valid = valid_df[~valid_df['user_id'].isin(full_users)]
    return items, test, valid, len(full_users)


def catalog_and_full_users(catalog_df, global_test_df, valid_df):
    """Catalog items, and the users whose training + validation + test items cover all of it."""
    parts = [catalog_df, valid_df, global_test_df]
    items = pd.Index(pd.concat([p['item_id'] for p in parts]).unique())
    used = pd.concat([p[['user_id', 'item_id']] for p in parts])
    n_used = used.drop_duplicates().groupby('user_id').size()
    return items, set(n_used[n_used >= len(items)].index)


def _write_inter(df, path):
    df_export = df.copy()
    if 'timestamp' in df_export.columns and pd.api.types.is_datetime64_any_dtype(df_export['timestamp']):
        df_export['timestamp'] = df_export['timestamp'].astype('int64') // 10**9
    df_export['label'] = df_export['rating']
    cols = ['user_id', 'item_id', 'rating', 'label'] + (['timestamp'] if 'timestamp' in df_export.columns else [])
    header = ['user_id:token', 'item_id:token', 'rating:float', 'label:float'] + \
             (['timestamp:float'] if 'timestamp' in df_export.columns else [])
    with open(path, 'w') as f:
        f.write('\t'.join(header) + '\n')
    df_export[cols].to_csv(path, sep='\t', mode='a', header=False, index=False)


def train_model_with_fixed_test(train_df, global_test_df, model_type='BPR', config_dict=None,
                                catalog_items=None, valid_df=None, seed=None):
    """
    Train a RecBole model on `train_df`, select it on `valid_df`, and evaluate on exactly
    the rows of `global_test_df`.

    The split is pinned with RecBole's benchmark files: temp_train.train.inter holds the
    training sample, temp_train.valid.inter the validation rows (each user's second-latest
    interaction, held out of every sample) and temp_train.test.inter the test rows.
    temp_train.item lists `catalog_items`, so every item of the catalog gets an id and is
    ranked, including items absent from the sample (their embeddings stay at
    initialisation). For full ranking RecBole masks a user's earlier-split items: training
    items when ranking for validation, training + validation items when ranking for test.

    Model selection:
      - iterative models: early stopping on validation NDCG@10, evaluated every epoch, at
        most CONFIG['epochs'] epochs, stopping_step 10; the best checkpoint (written to a
        temporary directory that is removed afterwards) is restored before testing;
      - EASE (closed form): reg_weight chosen from EASE_REG_WEIGHTS on validation NDCG@10.

    Returns:
        model, config, trainer, dataset, test_data_loader, info (dict)
    """
    import tempfile, shutil

    if valid_df is None:
        raise ValueError("valid_df is required (validation rows held out of every sample)")
    # no validation or test row may be in the training file (row identity = DataFrame index)
    leak = set(train_df.index) & (set(valid_df.index) | set(global_test_df.index))
    assert not leak, f"{len(leak)} validation/test rows are in the training sample"

    # -----------------------------------------------------------
    # 2.1 Save train / valid / test and the item catalog as benchmark files
    # -----------------------------------------------------------
    # RS_TMP_DATASET / RS_GPU_ID let several processes run side by side (own files, own GPU)
    tmp_dataset = os.environ.get('RS_TMP_DATASET', 'temp_train')
    dataset_dir = os.path.join('dataset', tmp_dataset)
    os.makedirs(dataset_dir, exist_ok=True)
    for stale in os.listdir(dataset_dir):          # the old single-file format must not be picked up
        os.remove(os.path.join(dataset_dir, stale))
    _write_inter(train_df, os.path.join(dataset_dir, f'{tmp_dataset}.train.inter'))
    _write_inter(valid_df, os.path.join(dataset_dir, f'{tmp_dataset}.valid.inter'))
    _write_inter(global_test_df, os.path.join(dataset_dir, f'{tmp_dataset}.test.inter'))
    if catalog_items is None:
        catalog_items = pd.concat([train_df['item_id'], valid_df['item_id'],
                                   global_test_df['item_id']]).unique()
    with open(os.path.join(dataset_dir, f'{tmp_dataset}.item'), 'w') as f:
        f.write('item_id:token\n')
        f.write('\n'.join(str(i) for i in catalog_items) + '\n')

    topk_values = [5, 10, 20]
    ckpt_dir = tempfile.mkdtemp(prefix='recbole_ckpt_')

    # -----------------------------------------------------------
    # 2.2 Base RecBole configuration
    # -----------------------------------------------------------
    base_config = {
        'model': model_type,
        'dataset': tmp_dataset,
        'data_path': 'dataset/',

        # Fields
        'USER_ID_FIELD': 'user_id',
        'ITEM_ID_FIELD': 'item_id',
        'RATING_FIELD': 'rating',
        'TIME_FIELD': 'timestamp',
        'LABEL_FIELD': 'label',  # For context-aware models like FM
        'load_col': {'inter': ['user_id', 'item_id', 'rating', 'label', 'timestamp'],
                     'item': ['item_id']},

        # Split pinned by the benchmark files (no re-splitting by RecBole)
        'benchmark_filename': ['train', 'valid', 'test'],
        'eval_args': {
            'mode': 'full',            # rank over the whole item catalog
            'order': 'TO',
            'group_by': 'user',
        },

        # Training and model selection
        'epochs': CONFIG['epochs'],
        'eval_step': 1,
        'stopping_step': 10,
        'valid_metric': 'NDCG@10',
        'checkpoint_dir': ckpt_dir,
        'train_batch_size': 2048,
        'eval_batch_size': max(1, min(EVAL_USERS_PER_BATCH, EVAL_MAX_PAIRS_PER_BATCH // (len(catalog_items) + 1)))
                           * (len(catalog_items) + 1),   # +1: padding item
        'learning_rate': 0.001,
        'embedding_size': 64,

        'metrics': ['Recall', 'Precision', 'NDCG', 'Hit', 'MRR', 'MAP'],
        'topk': topk_values,

        'seed': CONFIG['random_seed'] if seed is None else seed,
        'reproducibility': True,
        'gpu_id': os.environ.get('RS_GPU_ID', '0'),

        'save_dataset': False,
        'save_dataloaders': False,
        'show_progress': False,
    }
    # (Users who cannot be ranked are dropped once per dataset in eval_catalog.)

    # Model-specific configurations
    if model_type in ['FM', 'FFM', 'DeepFM', 'xDeepFM', 'AFM', 'NFM', 'DCN', 'DCNV2']:
        # Context-aware models need additional config
        base_config.update({
            'threshold': {'rating': 0.5},  # Binary threshold for implicit feedback
        })

    if config_dict:
        base_config.update(config_dict)

    try:
        # -------------------------------------------------------
        # 2.3 Create dataset and data loaders
        # -------------------------------------------------------
        config = Config(model=model_type, dataset=tmp_dataset, config_dict=base_config)
        init_seed(config['seed'], config['reproducibility'])
        dataset = create_dataset(config)
        train_data, valid_data, test_data = data_preparation(config, dataset)

        # The training dataloader holds exactly the sample's rows (no validation/test row),
        # and training negatives come from the sampler in phase "train".
        assert len(train_data.dataset.inter_feat) == len(train_df), \
            f"training rows {len(train_data.dataset.inter_feat)} != sample rows {len(train_df)}"
        assert len(valid_data.dataset.inter_feat) == len(valid_df)
        assert train_data._sampler is None or train_data._sampler.phase == 'train'
        # reference test loader with the previous batching, for the per-run equality check
        fast_ebs = config['eval_batch_size']
        config['eval_batch_size'] = REFERENCE_EVAL_BATCH_SIZE
        test_data.reference_loader = FullSortEvalDataLoader(config, test_data._dataset, test_data._sampler,
                                                            shuffle=False)
        config['eval_batch_size'] = fast_ebs
        test_data.valid_loader = valid_data      # for validation metrics of the selected model

        model_class = get_model(model_type)
        trainer_class = get_trainer(config['MODEL_TYPE'], model_type)
        info = {}

        if model_type == 'EASE':
            # closed form: choose reg_weight on validation NDCG@10
            best = None
            for reg in EASE_REG_WEIGHTS:
                config['reg_weight'] = reg
                init_seed(config['seed'], config['reproducibility'])
                model = model_class(config, train_data.dataset).to(config['device'])
                trainer = trainer_class(config, model)
                trainer.fit(train_data, valid_data=None, saved=False, show_progress=False)
                v = trainer.evaluate(valid_data, load_best_model=False, show_progress=False)
                info[f'valid_ndcg@10_reg{reg}'] = float(v['ndcg@10'])
                if best is None or v['ndcg@10'] > best[0]:
                    best = (v['ndcg@10'], reg, model, trainer)
            valid_score, reg, model, trainer = best
            config['reg_weight'] = reg
            info.update(ease_reg_weight=reg, valid_ndcg10=float(valid_score), best_epoch=np.nan)
        else:
            model = model_class(config, train_data.dataset).to(config['device'])
            trainer = trainer_class(config, model)
            # early stopping on validation NDCG@10, best checkpoint saved
            valid_score, _ = trainer.fit(train_data, valid_data=valid_data, saved=True,
                                         show_progress=False)
            checkpoint = torch.load(trainer.saved_model_file, map_location=config['device'],
                                    weights_only=False)
            model.load_state_dict(checkpoint['state_dict'])
            model.load_other_parameter(checkpoint.get('other_parameter'))
            info.update(valid_ndcg10=float(valid_score),
                        best_epoch=int(checkpoint.get('epoch', -1)) + 1,   # 1-based
                        ease_reg_weight=np.nan)

        # Every model is built over the full catalog (EASE and MultiDAE use item-sized matrices).
        assert getattr(model, 'n_items', dataset.item_num) == dataset.item_num, \
            f"model has {getattr(model, 'n_items', None)} items, dataset {dataset.item_num}"
    finally:
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    return model, config, trainer, dataset, test_data, info

def evaluate_model(model, config, trainer, test_data_loader, k=10):
    """
    Evaluate RecBole model on the provided test data loader.

    Parameters:
    -----------
    model : RecBole model
    config : Config
    trainer : Trainer
    test_data_loader : DataLoader
    k : int
        Top-K for evaluation

    Returns:
    --------
    tuple : (precision, ndcg, mrr, recall)
    """

    result = trainer.evaluate(
        test_data_loader,
        load_best_model=False,
        show_progress=False
    )

    if not result:
        return 0.0, 0.0, 0.0

    # Use the largest available k if requested k is not available
    available_k = k
    if f'precision@{k}' not in result:
        # Find the largest k that was actually computed
        topk_values = config['topk']
        available_k = max([k_val for k_val in topk_values if k_val <= k], default=topk_values[-1] if topk_values else 1)

    precision = result.get(f'precision@{available_k}', 0.0)
    ndcg = result.get(f'ndcg@{available_k}', 0.0)
    mrr = result.get(f'mrr@{available_k}', 0.0)
    recall = result.get(f'recall@{available_k}', 0.0)

    return precision, ndcg, mrr,recall



# =============================================================================
# PERTURBATION ANALYSIS FUNCTIONS
# =============================================================================

def holdout_mode(dataset_name, data_path='dataset/'):
    """'temporal' if the dataset's .inter file has a timestamp column (after the column
    mapping of load_inter_file), else 'random'."""
    with open(os.path.join(data_path, dataset_name, f'{dataset_name}.inter')) as f:
        cols = [c.split(':')[0] for c in f.readline().rstrip('\n').split('\t')]
    return 'temporal' if ('timestamp' in cols or 'time_start' in cols) else 'random'


def holdout_split(df, mode, seed=42):
    """
    Per user: test = the latest interaction, validation = the second latest
    (mode 'temporal', stable sort by timestamp), or two distinct random interactions
    drawn with a fixed seed (mode 'random', for datasets without timestamps).
    A user needs >= 2 interactions for a test row and >= 3 for a validation row, so
    that at least one training row is left. Returns (train_df, valid_df, test_df).
    """
    if mode == 'temporal':
        order = df.sort_values(['user_id', 'timestamp'], kind='stable')
        pos_from_end = order.groupby('user_id').cumcount(ascending=False)
    elif mode == 'random':
        rng = np.random.RandomState(seed)
        order = df.sort_values(['user_id'], kind='stable')
        key = pd.Series(rng.rand(len(order)), index=order.index)
        shuffled = order.assign(_r=key).sort_values(['user_id', '_r'], kind='stable')
        pos_from_end = shuffled.groupby('user_id').cumcount().reindex(order.index)
    else:
        raise ValueError(mode)
    n = order.groupby('user_id')['user_id'].transform('count')
    is_test = (pos_from_end == 0) & (n >= 2)
    is_valid = (pos_from_end == 1) & (n >= 3)
    test_df, valid_df = order[is_test], order[is_valid]
    train_df = order[~is_test & ~is_valid]
    assert not (set(train_df.index) & (set(test_df.index) | set(valid_df.index)))
    return train_df, valid_df, test_df


# v6: test = latest, validation = second latest (random on datasets without timestamps),
# both removed before any scoring; the cache stores global_valid_df and holdout_mode.
# (v4: last row in DataFrame order held out, no validation set.)
CACHE_VERSION = 'v6'


def difficult_cache_path(dataset_name):
    return os.path.join(CONFIG['cache_dir'],
                        f'difficult_ratings_{dataset_name}_{CACHE_VERSION}_per_user_temporal.pkl')


def compute_difficult_ratings(df, dataset_name, force_recompute=False, hold_out=None):
    """
    Compute perturbation impact to identify difficult-to-predict ratings.

    This function performs structural perturbation analysis to identify which
    ratings are most difficult to predict. Results are cached to avoid recomputation.

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with user_id, item_id, rating, timestamp
    dataset_name : str
        Name of the dataset (for caching)
    force_recompute : bool
        Force recomputation even if cache exists

    Returns:
    --------
    dict : {
        'indices_sorted': np.array of indices sorted by difficulty (hardest first),
        'indices_sorted_inverted': np.array of indices sorted by difficulty (easiest first),
        'squared_errors': dict of {index: squared_error},
        'global_train_df': pd.DataFrame,
        'global_test_df': pd.DataFrame,
        'user_map': mapping from user_id to matrix row index,
        'item_map': mapping from item_id to matrix column index
    }
    """
    cache_file = difficult_cache_path(dataset_name)

    # Check cache
    if not force_recompute and os.path.exists(cache_file):
        print(f"  Loading cached difficult ratings for {dataset_name}...")
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    print(f"  Computing difficult ratings for {dataset_name}...")
    print(f"    This may take several minutes...")

    # Hold out test (latest) and validation (second latest) per user BEFORE any scoring:
    # the SC score and every baseline score see the remaining training rows only.
    mode = holdout_mode(dataset_name) if hold_out is None else hold_out
    global_train_df, global_valid_df, global_test_df = holdout_split(
        df, mode, seed=CONFIG['random_seed'])

    print(f"    Hold-out: {mode}")
    print(f"    Training set: {len(global_train_df):,} ratings")
    print(f"    Validation set: {len(global_valid_df):,} ratings")
    print(f"    Test set: {len(global_test_df):,} ratings")

    # Create partitions
    all_indices = global_train_df.index.to_numpy()
    shuffled_indices = np.random.permutation(all_indices)
    index_partitions = np.array_split(shuffled_indices, CONFIG['n_partitions'])

    # Convert to sparse matrix
    M, user_map, item_map = convert_to_sparse_matrix(global_train_df)
    M = M.astype('float32')

    # Adjust n_components if needed
    n_components = min(CONFIG['n_components'], int(min(M.shape) / 4))
    print(f"    Using {n_components} SVD components")

    # Compute perturbation impact
    squared_errors = {}

    # Same perturbation as analytical_structural_perturbation_v2: a share alpha of the
    # perturbed entries has its values shuffled, the remaining (1 - alpha) is relocated
    # to empty cells. Binary/implicit data: alpha = 0 (relocation only).
    alpha = CONFIG.get('alpha', 0.7)
    unique_values = np.unique(M.data)
    is_binary = len(unique_values) <= 2 and all(v in [0.0, 1.0] for v in unique_values)
    if is_binary and alpha > 0:
        print(f"    Binary/implicit feedback detected: alpha {alpha} -> 0.0 (relocation only)")
        alpha = 0.0
    print(f"    Perturbation per partition: value shuffling {alpha:.0%}, relocation {1 - alpha:.0%}")

    for partition_idx, indices in enumerate(index_partitions, 1):
        print(f"    Processing partition {partition_idx}/{CONFIG['n_partitions']}...", end=" ")

        # Start from the unperturbed data so that only this partition is perturbed.
        # (Previously df_random was never reset and the shuffles accumulated:
        # partition j was scored against a matrix with partitions 1..j shuffled.)
        df_random = global_train_df.copy()

        # Split the partition (already in random order) into value and structural parts
        n_value = int(round(alpha * len(indices)))
        value_indices, struct_indices = indices[:n_value], indices[n_value:]

        # Value perturbation: permute the ratings of the value part
        if n_value > 0:
            df_random.loc[value_indices, 'rating'] = np.random.permutation(
                df_random.loc[value_indices, 'rating'].values
            )

        # Map dataframe indices to matrix coordinates
        mapped_indices = [
            (idx, user_map[global_train_df.loc[idx, 'user_id']],
             item_map[global_train_df.loc[idx, 'item_id']])
            for idx in indices
        ]

        # Create perturbed matrix
        M_P, _, _ = convert_to_sparse_matrix(df_random)
        M_P = M_P.astype('float32')

        # Structural perturbation: move each rating of the structural part to an empty cell
        if len(struct_indices) > 0:
            M_P = M_P.tolil()
            zero_cells = sample_zero_forever(M)
            for _, row, col in mapped_indices[n_value:]:
                new_row, new_col = next(zero_cells)
                M_P[new_row, new_col] = M[row, col]
                M_P[row, col] = 0
            M_P = M_P.tocsr()
            M_P.eliminate_zeros()

        # Compute perturbation impact
        (U, sigma_tilde_diag, Vt), Sigma, Sigma_tilde = compute_perturbation_impact(
            M, M_P, n_components, timing_flag=False
        )

        # Calculate squared error for each rating
        # Compute predictions on-demand instead of using materialized M_tilde
        for idx, row, col in mapped_indices:
            true_rating = M[row, col]
            predicted_rating = np.dot(U[row, :] * sigma_tilde_diag, Vt[:, col])
            squared_error = (true_rating - predicted_rating) ** 2
            squared_errors[idx] = squared_error

        avg_error = np.mean([squared_errors[idx] for idx, _, _ in mapped_indices])
        print(f"Done (avg error: {avg_error:.4f})")

    # Sort by squared error
    indices_sorted = np.array(sorted(squared_errors.keys(),
                                    key=lambda x: squared_errors[x], reverse=True))
    indices_sorted_inverted = np.array(sorted(squared_errors.keys(),
                                             key=lambda x: squared_errors[x], reverse=False))

    errors_sorted = np.array([squared_errors[idx] for idx in indices_sorted])

    print(f"    Difficulty statistics:")
    print(f"      Mean error: {errors_sorted.mean():.4f}")
    print(f"      Max error: {errors_sorted.max():.4f}")
    print(f"      Min error: {errors_sorted.min():.4f}")

    # Organize difficulty scores by user (for stratified per-user sampling)
    print(f"    Organizing per-user difficulty rankings...")
    per_user_difficulty = {}

    # Group once instead of filtering repeatedly (much faster!)
    grouped = global_train_df.groupby('user_id', sort=False)

    for user_id, user_data in grouped:
        # Get this user's rating indices (already filtered by groupby)
        user_indices = user_data.index.to_numpy()

        # Extract their difficulty scores
        user_errors = {
            idx: squared_errors[idx]
            for idx in user_indices
            if idx in squared_errors
        }

        # Sort by difficulty (descending = hardest first)
        user_indices_sorted = np.array(sorted(
            user_errors.keys(),
            key=lambda x: user_errors[x],
            reverse=True
        ))

        # Inverted (ascending = easiest first)
        user_indices_sorted_inverted = user_indices_sorted[::-1]

        # Sort by timestamp (descending = most recent first) for temporal strategy
        # user_data is already grouped, so we can sort it directly
        if 'timestamp' in user_data.columns:
            user_data_temporal = user_data.sort_values('timestamp', ascending=False)
        else:
            # Fallback: use index order (assuming higher indices = more recent)
            user_data_temporal = user_data.sort_index(ascending=False)

        user_indices_sorted_temporal = user_data_temporal.index.to_numpy()

        per_user_difficulty[user_id] = {
            'indices_sorted': user_indices_sorted,
            'indices_sorted_inverted': user_indices_sorted_inverted,
            'indices_sorted_temporal': user_indices_sorted_temporal,
            'squared_errors': user_errors,
            'n_ratings': len(user_indices)
        }

    print(f"    Organized {len(per_user_difficulty)} users")

    # Package results
    result = {
        'per_user_difficulty': per_user_difficulty,  # NEW: Per-user rankings
        'global_train_df': global_train_df,
        'global_valid_df': global_valid_df,
        'global_test_df': global_test_df,
        'holdout_mode': mode,
        'user_map': user_map,
        'item_map': item_map
    }

    # Cache results
    print(f"    Caching results to {cache_file}")
    with open(cache_file, 'wb') as f:
        pickle.dump(result, f)

    return result


# =============================================================================
# EXPERIMENT EXECUTION FUNCTIONS
# =============================================================================

def run_single_experiment(train_sample_df, global_test_df, algorithm, strategy,
                         sampling_rate, n_ratings, catalog_df=None, valid_df=None, seed=None):
    """
    Run a single experiment: train model and evaluate.

    Parameters:
    -----------
    train_sample_df : pd.DataFrame
        Training sample
    global_test_df : pd.DataFrame
        Fixed global test set. Every row is evaluated, whatever the sample contains
        (users/items missing from the sample keep untrained embeddings).
    algorithm : str
        RS algorithm name
    strategy : str
        Sampling strategy name
    sampling_rate : int
        Sampling rate percentage
    n_ratings : int
        Number of ratings in sample
    catalog_df : pd.DataFrame
        Full training set of the dataset. Its items (plus test-only items) form the item
        catalog ranked for every strategy and rate. Required for comparable results.

    Returns:
    --------
    dict : Result dictionary with metrics
    """
    try:
        # Same test rows and same item catalog for every strategy and rate. (The test set
        # used to be filtered to the users/items of each training sample, so every
        # strategy was scored on a different test set and catalog.)
        if catalog_df is None:
            raise ValueError("catalog_df (the full training set) is required")
        catalog_items, test_df, valid_eval_df, n_dropped = eval_catalog(
            catalog_df, global_test_df, valid_df)
        # Users who have seen the whole catalog cannot be given negatives by RecBole's sampler,
        # even when they only appear in training: drop them from the sample too (the same users
        # for every strategy and model of the dataset).
        if n_dropped:
            _, full_users = catalog_and_full_users(catalog_df, global_test_df,
                                                   valid_df if valid_df is not None else global_test_df.iloc[:0])
            n_before = len(train_sample_df)
            train_sample_df = train_sample_df[~train_sample_df['user_id'].isin(full_users)]
            n_train_rows_dropped = n_before - len(train_sample_df)
        else:
            n_train_rows_dropped = 0

        # Train model (selected on the validation rows)
        model, config, trainer, dataset, test_data, info = train_model_with_fixed_test(
            train_sample_df, test_df, model_type=algorithm, catalog_items=catalog_items,
            valid_df=valid_eval_df, seed=seed
        )
        n_eval_rows = len(test_data.dataset.inter_feat)
        if n_eval_rows != len(test_df) or dataset.item_num - 1 != len(catalog_items):
            raise RuntimeError(f"evaluation not pinned: {n_eval_rows} test rows evaluated "
                               f"(expected {len(test_df)}), {dataset.item_num - 1} items ranked "
                               f"(expected {len(catalog_items)})")

        # Evaluate
        precision, ndcg, mrr, recall = evaluate_model(
            model, config, trainer, test_data, k=CONFIG['eval_k']
        )
        # Batching must not change any metric: re-evaluate with the previous batching
        fast = trainer.evaluate(test_data, load_best_model=False, show_progress=False)
        ref = trainer.evaluate(test_data.reference_loader, load_best_model=False, show_progress=False)
        eval_check_max_diff = max(abs(float(fast[k]) - float(ref[k])) for k in ref)
        vres = trainer.evaluate(test_data.valid_loader, load_best_model=False, show_progress=False)
        # Batched and one-user evaluation can differ by float rounding in the GPU matrix product,
        # which may flip a tie at rank 10 (seen once: 1e-4 on LightGCN / jester). Accept up to
        # EVAL_CHECK_TOLERANCE; the deviation of every run is recorded.
        if eval_check_max_diff > EVAL_CHECK_TOLERANCE:
            raise RuntimeError(f"evaluation batching changed the metrics (max diff {eval_check_max_diff})")

        # Clear GPU memory
        del model, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()

        return {
            'sampling_rate': sampling_rate,
            'strategy': strategy,
            'precision': precision,
            'ndcg': ndcg,
            'mrr': mrr,
            'recall': recall,
            'n_ratings': n_ratings,
            'n_test_rows': len(test_df),
            'n_catalog_items': len(catalog_items),
            'n_test_users_dropped': n_dropped,
            'n_train_rows_dropped_full_users': n_train_rows_dropped,
            'n_sample_items': train_sample_df['item_id'].nunique(),
            'n_valid_rows': len(valid_eval_df),
            # same (user, item) pair as a held-out row but a different (earlier) row
            'n_test_pairs_in_sample': int(pd.MultiIndex.from_frame(test_df[['user_id', 'item_id']]).isin(
                pd.MultiIndex.from_frame(train_sample_df[['user_id', 'item_id']])).sum()),
            'train_seed': config['seed'],
            'eval_batch_users': config['eval_batch_size'] // (len(catalog_items) + 1),
            'eval_check_max_diff': eval_check_max_diff,
            # every metric RecBole computed on test (topk 5, 10, 20), e.g. 'ndcg@20'
            **{f'test_{k}': float(v) for k, v in fast.items()},
            **{f'valid_{k}': float(v) for k, v in vres.items()},
            **info,
            'status': 'success'
        }

    except Exception as e:
        import traceback
        print(f"      ERROR: {str(e)}")
        print(f"      Traceback: {traceback.format_exc()}")
        return {
            'sampling_rate': sampling_rate,
            'strategy': strategy,
            'precision': 0.0,
            'ndcg': 0.0,
            'mrr': 0.0,
            'recall': 0.0,
            'n_ratings': n_ratings,
            'status': 'failed',
            'error': str(e)
        }


def stratified_per_user_sample(global_train_df, per_user_difficulty,
                               sampling_rate, strategy='difficult'):
    """
    Sample ratings using stratified per-user sampling.

    Ensures:
    - Each user contributes X% of their ratings
    - Minimum 1 rating per user (even at low sampling rates)
    - Strategy (difficult/random/easy) applied per-user

    Parameters:
    -----------
    global_train_df : pd.DataFrame
        All available training data
    per_user_difficulty : dict
        Per-user difficulty rankings from compute_difficult_ratings()
        Structure: {user_id: {'indices_sorted': array, 'n_ratings': int, ...}}
    sampling_rate : int
        Percentage to sample (0-100)
    strategy : str
        'difficult', 'random', or 'difficult_inverse'

    Returns:
    --------
    pd.DataFrame : Sampled training data, shuffled
    """
    sampled_indices = []

    for user_id, user_data in per_user_difficulty.items():
        n_user_ratings = user_data['n_ratings']

        # Guarantee at least 1 rating per user
        n_samples = int(n_user_ratings * sampling_rate / 100)
        if n_samples == 0:
            continue  # Skip this user

        # Get indices based on strategy
        if strategy == 'difficult':
            # Hardest ratings first
            available_indices = user_data['indices_sorted']
        elif strategy == 'difficult_inverse':
            # Easiest ratings first
            available_indices = user_data['indices_sorted_inverted']
        elif strategy == 'random':
            # Random order (shuffle the sorted indices)
            available_indices = np.random.permutation(user_data['indices_sorted'])
        elif strategy == 'temporal':
            # Most recent ratings first (pre-computed)
            available_indices = user_data['indices_sorted_temporal']
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # # Handle edge case: user has no difficulty scores computed
        # if len(available_indices) == 0:
        #     # Fallback: randomly sample from user's actual ratings
        #     user_mask = global_train_df['user_id'] == user_id
        #     user_all_indices = global_train_df[user_mask].index.to_numpy()
        #     available_indices = np.random.permutation(user_all_indices)

        # Take top n_samples indices for this user (limit to available)
        n_samples = min(n_samples, len(available_indices))
        selected = available_indices[:n_samples]
        sampled_indices.extend(selected)

    # Validate: check that all sampled indices exist in global_train_df (use set for O(1) lookups)
    valid_indices_set = set(global_train_df.index)
    sampled_indices = [idx for idx in sampled_indices if idx in valid_indices_set]

    if len(sampled_indices) == 0:
        raise ValueError("No valid indices after sampling!")

    # Create sampled dataframe and shuffle
    sampled_df = global_train_df.loc[sampled_indices].copy()
    sampled_df = sampled_df.sample(frac=1, random_state=CONFIG['random_seed'])

    return sampled_df


def run_experiments_for_dataset(dataset_name, algorithm, difficult_data):
    """
    Run all experiments for one dataset and one algorithm.

    Parameters:
    -----------
    dataset_name : str
        Name of the dataset
    algorithm : str
        RS algorithm name
    difficult_data : dict
        Perturbation analysis results from compute_difficult_ratings()

    Returns:
    --------
    pd.DataFrame : Results for all experiments
    """
    results = []

    # Extract data structures (updated for per-user sampling)
    global_train_df = difficult_data['global_train_df']
    global_test_df = difficult_data['global_test_df']
    global_valid_df = difficult_data['global_valid_df']
    per_user_difficulty = difficult_data['per_user_difficulty']

    for sampling_rate in CONFIG['sampling_rates']:
        # Calculate expected total samples (for reporting)
        total_samples = sum(
            max(1, int(user_data['n_ratings'] * sampling_rate / 100))
            for user_data in per_user_difficulty.values()
        )

        print(f"    Sampling rate: {sampling_rate}% (~{total_samples:,} ratings)")

        # Strategy 1: DIFFICULT (per-user)
        print(f"      [1/4] Per-user difficult sampling...", end=" ")
        difficult_df = stratified_per_user_sample(
            global_train_df, per_user_difficulty,
            sampling_rate, strategy='difficult'
        )

        result = run_single_experiment(
            difficult_df, global_test_df, algorithm,
            'difficult', sampling_rate, len(difficult_df),
            catalog_df=global_train_df, valid_df=global_valid_df
        )
        result['dataset'] = dataset_name
        result['algorithm'] = algorithm
        results.append(result)
        print(f"P@{CONFIG['eval_k']}={result['precision']:.4f}")

        # Strategy 2: RANDOM (per-user)
        print(f"      [2/4] Per-user random sampling...", end=" ")
        random_df = stratified_per_user_sample(
            global_train_df, per_user_difficulty,
            sampling_rate, strategy='random'
        )

        result = run_single_experiment(
            random_df, global_test_df, algorithm,
            'random', sampling_rate, len(random_df),
            catalog_df=global_train_df, valid_df=global_valid_df
        )
        result['dataset'] = dataset_name
        result['algorithm'] = algorithm
        results.append(result)
        print(f"P@{CONFIG['eval_k']}={result['precision']:.4f}")

        # Strategy 3: EASY (per-user)
        print(f"      [3/4] Per-user easiest sampling...", end=" ")
        easy_df = stratified_per_user_sample(
            global_train_df, per_user_difficulty,
            sampling_rate, strategy='difficult_inverse'
        )

        result = run_single_experiment(
            easy_df, global_test_df, algorithm,
            'difficult_inverse', sampling_rate, len(easy_df),
            catalog_df=global_train_df, valid_df=global_valid_df
        )
        result['dataset'] = dataset_name
        result['algorithm'] = algorithm
        results.append(result)
        print(f"P@{CONFIG['eval_k']}={result['precision']:.4f}")

        # Strategy 4: TEMPORAL (per-user)
        print(f"      [4/4] Per-user temporal sampling...", end=" ")
        temporal_df = stratified_per_user_sample(
            global_train_df, per_user_difficulty,
            sampling_rate, strategy='temporal'
        )

        result = run_single_experiment(
            temporal_df, global_test_df, algorithm,
            'temporal', sampling_rate, len(temporal_df),
            catalog_df=global_train_df, valid_df=global_valid_df
        )
        result['dataset'] = dataset_name
        result['algorithm'] = algorithm
        results.append(result)
        print(f"P@{CONFIG['eval_k']}={result['precision']:.4f}")

    return pd.DataFrame(results)


# =============================================================================
# RELATIVE PERFORMANCE ANALYSIS (RPA)
# =============================================================================

def calculate_rpa(results_df):
    """
    Calculate Relative Performance Analysis: percentage improvement vs 100% baseline.

    Formula: RPA = (metric@X% - metric@100%) / metric@100% * 100

    Parameters:
    -----------
    results_df : pd.DataFrame
        Results with columns: dataset, algorithm, sampling_rate, strategy, metrics

    Returns:
    --------
    pd.DataFrame : Results with additional RPA columns
    """
    results_df = results_df.copy()

    # Add RPA columns
    results_df['precision_rpa'] = 0.0
    results_df['ndcg_rpa'] = 0.0
    results_df['mrr_rpa'] = 0.0
    results_df['recall_rpa'] = 0.0

    # Calculate RPA for each dataset + algorithm + strategy combination
    for (dataset, algorithm, strategy), group in results_df.groupby(['dataset', 'algorithm', 'strategy']):
        # Get 100% baseline
        baseline = group[group['sampling_rate'] == 100]
        if len(baseline) == 0:
            continue

        baseline_precision = baseline['precision'].values[0]
        baseline_ndcg = baseline['ndcg'].values[0]
        baseline_mrr = baseline['mrr'].values[0]
        baseline_recall = baseline['recall'].values[0]

        # Avoid division by zero
        if baseline_precision == 0:
            baseline_precision = 1e-10
        if baseline_ndcg == 0:
            baseline_ndcg = 1e-10
        if baseline_mrr == 0:
            baseline_mrr = 1e-10
        if baseline_recall == 0:
            baseline_recall = 1e-10

        # Calculate RPA for each sampling rate
        mask = ((results_df['dataset'] == dataset) &
                (results_df['algorithm'] == algorithm) &
                (results_df['strategy'] == strategy))

        results_df.loc[mask, 'precision_rpa'] = (
            (results_df.loc[mask, 'precision'] - baseline_precision) / baseline_precision * 100
        )
        results_df.loc[mask, 'ndcg_rpa'] = (
            (results_df.loc[mask, 'ndcg'] - baseline_ndcg) / baseline_ndcg * 100
        )
        results_df.loc[mask, 'mrr_rpa'] = (
            (results_df.loc[mask, 'mrr'] - baseline_mrr) / baseline_mrr * 100
        )
        results_df.loc[mask, 'recall_rpa'] = (
            (results_df.loc[mask, 'recall'] - baseline_recall) / baseline_recall * 100
        )

    return results_df


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def plot_metrics(results_df, dataset_name, algorithm):
    """
    Generate standard metric plots (Precision, NDCG, MRR, Recall).

    Parameters:
    -----------
    results_df : pd.DataFrame
        Results for this dataset and algorithm
    dataset_name : str
        Name of the dataset
    algorithm : str
        RS algorithm name
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # Color scheme
    color_difficult = '#E63946'
    color_random = '#457B9D'
    color_easy = '#1EC423'
    color_temporal = '#F77F00'

    # Filter data
    data = results_df[(results_df['dataset'] == dataset_name) &
                      (results_df['algorithm'] == algorithm)]

    difficult_data = data[data['strategy'] == 'difficult'].sort_values('sampling_rate')
    random_data = data[data['strategy'] == 'random'].sort_values('sampling_rate')
    easy_data = data[data['strategy'] == 'difficult_inverse'].sort_values('sampling_rate')
    temporal_data = data[data['strategy'] == 'temporal'].sort_values('sampling_rate')

    # Plot 1: Precision
    axes[0].plot(difficult_data['sampling_rate'], difficult_data['precision'],
                 marker='o', linewidth=2.5, markersize=8,
                 color=color_difficult, label='Difficult', linestyle='-')
    axes[0].plot(random_data['sampling_rate'], random_data['precision'],
                 marker='s', linewidth=2.5, markersize=8,
                 color=color_random, label='Random', linestyle='--')
    axes[0].plot(easy_data['sampling_rate'], easy_data['precision'],
                 marker='^', linewidth=2.5, markersize=8,
                 color=color_easy, label='Easiest', linestyle=':')
    axes[0].plot(temporal_data['sampling_rate'], temporal_data['precision'],
                 marker='D', linewidth=2.5, markersize=8,
                 color=color_temporal, label='Temporal', linestyle='-.')
    axes[0].set_xlabel('Sampling Rate (%)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel(f'Precision@{CONFIG["eval_k"]}', fontsize=12, fontweight='bold')
    axes[0].set_title(f'Precision@{CONFIG["eval_k"]}', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, linestyle='--')
    axes[0].legend(fontsize=11, loc='best')
    axes[0].set_xticks(CONFIG['sampling_rates'])

    # Plot 2: NDCG
    axes[1].plot(difficult_data['sampling_rate'], difficult_data['ndcg'],
                 marker='o', linewidth=2.5, markersize=8,
                 color=color_difficult, label='Difficult', linestyle='-')
    axes[1].plot(random_data['sampling_rate'], random_data['ndcg'],
                 marker='s', linewidth=2.5, markersize=8,
                 color=color_random, label='Random', linestyle='--')
    axes[1].plot(easy_data['sampling_rate'], easy_data['ndcg'],
                 marker='^', linewidth=2.5, markersize=8,
                 color=color_easy, label='Easiest', linestyle=':')
    axes[1].plot(temporal_data['sampling_rate'], temporal_data['ndcg'],
                 marker='D', linewidth=2.5, markersize=8,
                 color=color_temporal, label='Temporal', linestyle='-.')
    axes[1].set_xlabel('Sampling Rate (%)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel(f'NDCG@{CONFIG["eval_k"]}', fontsize=12, fontweight='bold')
    axes[1].set_title(f'NDCG@{CONFIG["eval_k"]}', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].legend(fontsize=11, loc='best')
    axes[1].set_xticks(CONFIG['sampling_rates'])

    # Plot 3: MRR
    axes[2].plot(difficult_data['sampling_rate'], difficult_data['mrr'],
                 marker='o', linewidth=2.5, markersize=8,
                 color=color_difficult, label='Difficult', linestyle='-')
    axes[2].plot(random_data['sampling_rate'], random_data['mrr'],
                 marker='s', linewidth=2.5, markersize=8,
                 color=color_random, label='Random', linestyle='--')
    axes[2].plot(easy_data['sampling_rate'], easy_data['mrr'],
                 marker='^', linewidth=2.5, markersize=8,
                 color=color_easy, label='Easiest', linestyle=':')
    axes[2].plot(temporal_data['sampling_rate'], temporal_data['mrr'],
                 marker='D', linewidth=2.5, markersize=8,
                 color=color_temporal, label='Temporal', linestyle='-.')
    axes[2].set_xlabel('Sampling Rate (%)', fontsize=12, fontweight='bold')
    axes[2].set_ylabel(f'MRR@{CONFIG["eval_k"]}', fontsize=12, fontweight='bold')
    axes[2].set_title(f'MRR@{CONFIG["eval_k"]}', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3, linestyle='--')
    axes[2].legend(fontsize=11, loc='best')
    axes[2].set_xticks(CONFIG['sampling_rates'])
    
    # Plot 4: Recall
    axes[3].plot(difficult_data['sampling_rate'], difficult_data['recall'],
                 marker='o', linewidth=2.5, markersize=8,
                 color=color_difficult, label='Difficult', linestyle='-')
    axes[3].plot(random_data['sampling_rate'], random_data['recall'],
                 marker='s', linewidth=2.5, markersize=8,
                 color=color_random, label='Random', linestyle='--')
    axes[3].plot(easy_data['sampling_rate'], easy_data['recall'],
                 marker='^', linewidth=2.5, markersize=8,
                 color=color_easy, label='Easiest', linestyle=':')
    axes[3].plot(temporal_data['sampling_rate'], temporal_data['recall'],
                 marker='D', linewidth=2.5, markersize=8,
                 color=color_temporal, label='Temporal', linestyle='-.')
    axes[3].set_xlabel('Sampling Rate (%)', fontsize=12, fontweight='bold')
    axes[3].set_ylabel(f'Recall@{CONFIG["eval_k"]}', fontsize=12, fontweight='bold')
    axes[3].set_title(f'Recall@{CONFIG["eval_k"]}', fontsize=14, fontweight='bold')
    axes[3].grid(True, alpha=0.3, linestyle='--')
    axes[3].legend(fontsize=11, loc='best')
    axes[3].set_xticks(CONFIG['sampling_rates'])    
    

    plt.suptitle(f'{dataset_name} - {algorithm}', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    # Save
    filename = f'{dataset_name}_{algorithm}_metrics.png'
    filepath = os.path.join(CONFIG['plots_dir'], filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"      Saved metrics plot: {filepath}")


def plot_rpa(results_df, dataset_name, algorithm):
    """
    Generate Relative Performance Analysis plots.

    Parameters:
    -----------
    results_df : pd.DataFrame
        Results with RPA columns
    dataset_name : str
        Name of the dataset
    algorithm : str
        RS algorithm name
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # Color scheme
    color_difficult = '#E63946'
    color_random = '#457B9D'
    color_easy = '#1EC423'
    color_temporal = '#F77F00'

    # Filter data (exclude 100% as it's the baseline)
    data = results_df[(results_df['dataset'] == dataset_name) &
                      (results_df['algorithm'] == algorithm) &
                      (results_df['sampling_rate'] != 100)]

    difficult_data = data[data['strategy'] == 'difficult'].sort_values('sampling_rate')
    random_data = data[data['strategy'] == 'random'].sort_values('sampling_rate')
    easy_data = data[data['strategy'] == 'difficult_inverse'].sort_values('sampling_rate')
    temporal_data = data[data['strategy'] == 'temporal'].sort_values('sampling_rate')

    # Plot 1: Precision RPA
    axes[0].plot(difficult_data['sampling_rate'], difficult_data['precision_rpa'],
                 marker='o', linewidth=2.5, markersize=8,
                 color=color_difficult, label='Difficult', linestyle='-')
    axes[0].plot(random_data['sampling_rate'], random_data['precision_rpa'],
                 marker='s', linewidth=2.5, markersize=8,
                 color=color_random, label='Random', linestyle='--')
    axes[0].plot(easy_data['sampling_rate'], easy_data['precision_rpa'],
                 marker='^', linewidth=2.5, markersize=8,
                 color=color_easy, label='Easiest', linestyle=':')
    axes[0].plot(temporal_data['sampling_rate'], temporal_data['precision_rpa'],
                 marker='D', linewidth=2.5, markersize=8,
                 color=color_temporal, label='Temporal', linestyle='-.')
    axes[0].axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    axes[0].set_xlabel('Sampling Rate (%)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('RPA (%)', fontsize=12, fontweight='bold')
    axes[0].set_title(f'Precision@{CONFIG["eval_k"]} RPA', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, linestyle='--')
    axes[0].legend(fontsize=11, loc='best')

    # Plot 2: NDCG RPA
    axes[1].plot(difficult_data['sampling_rate'], difficult_data['ndcg_rpa'],
                 marker='o', linewidth=2.5, markersize=8,
                 color=color_difficult, label='Difficult', linestyle='-')
    axes[1].plot(random_data['sampling_rate'], random_data['ndcg_rpa'],
                 marker='s', linewidth=2.5, markersize=8,
                 color=color_random, label='Random', linestyle='--')
    axes[1].plot(easy_data['sampling_rate'], easy_data['ndcg_rpa'],
                 marker='^', linewidth=2.5, markersize=8,
                 color=color_easy, label='Easiest', linestyle=':')
    axes[1].plot(temporal_data['sampling_rate'], temporal_data['ndcg_rpa'],
                 marker='D', linewidth=2.5, markersize=8,
                 color=color_temporal, label='Temporal', linestyle='-.')
    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    axes[1].set_xlabel('Sampling Rate (%)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('RPA (%)', fontsize=12, fontweight='bold')
    axes[1].set_title(f'NDCG@{CONFIG["eval_k"]} RPA', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].legend(fontsize=11, loc='best')

    # Plot 3: MRR RPA
    axes[2].plot(difficult_data['sampling_rate'], difficult_data['mrr_rpa'],
                 marker='o', linewidth=2.5, markersize=8,
                 color=color_difficult, label='Difficult', linestyle='-')
    axes[2].plot(random_data['sampling_rate'], random_data['mrr_rpa'],
                 marker='s', linewidth=2.5, markersize=8,
                 color=color_random, label='Random', linestyle='--')
    axes[2].plot(easy_data['sampling_rate'], easy_data['mrr_rpa'],
                 marker='^', linewidth=2.5, markersize=8,
                 color=color_easy, label='Easiest', linestyle=':')
    axes[2].plot(temporal_data['sampling_rate'], temporal_data['mrr_rpa'],
                 marker='D', linewidth=2.5, markersize=8,
                 color=color_temporal, label='Temporal', linestyle='-.')
    axes[2].axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    axes[2].set_xlabel('Sampling Rate (%)', fontsize=12, fontweight='bold')
    axes[2].set_ylabel('RPA (%)', fontsize=12, fontweight='bold')
    axes[2].set_title(f'MRR@{CONFIG["eval_k"]} RPA', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3, linestyle='--')
    axes[2].legend(fontsize=11, loc='best')
    
    # Plot 4: Recall RPA
    axes[3].plot(difficult_data['sampling_rate'], difficult_data['recall_rpa'],
                 marker='o', linewidth=2.5, markersize=8,
                 color=color_difficult, label='Difficult', linestyle='-')
    axes[3].plot(random_data['sampling_rate'], random_data['recall_rpa'],
                 marker='s', linewidth=2.5, markersize=8,
                 color=color_random, label='Random', linestyle='--')
    axes[3].plot(easy_data['sampling_rate'], easy_data['recall_rpa'],
                 marker='^', linewidth=2.5, markersize=8,
                 color=color_easy, label='Easiest', linestyle=':')
    axes[3].plot(temporal_data['sampling_rate'], temporal_data['recall_rpa'],
                 marker='D', linewidth=2.5, markersize=8,
                 color=color_temporal, label='Temporal', linestyle='-.')
    axes[3].axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    axes[3].set_xlabel('Sampling Rate (%)', fontsize=12, fontweight='bold')
    axes[3].set_ylabel('RPA (%)', fontsize=12, fontweight='bold')
    axes[3].set_title(f'Recall@{CONFIG["eval_k"]} RPA', fontsize=14, fontweight='bold')
    axes[3].grid(True, alpha=0.3, linestyle='--')
    axes[3].legend(fontsize=11, loc='best')

    plt.suptitle(f'{dataset_name} - {algorithm} - Relative Performance Analysis',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    # Save
    filename = f'{dataset_name}_{algorithm}_rpa.png'
    filepath = os.path.join(CONFIG['plots_dir'], filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"      Saved RPA plot: {filepath}")


def plot_aggregated_comparison(results_df):
    """
    Generate aggregated comparison plots across datasets (one plot per algorithm).

    Parameters:
    -----------
    results_df : pd.DataFrame
        All results with RPA columns
    """
    color_difficult = '#E63946'
    color_random = '#457B9D'
    color_easy = '#1EC423'

    # Get unique algorithms
    algorithms = results_df['algorithm'].unique()

    # Create one aggregated plot per algorithm
    for algorithm in algorithms:
        print(f"  Creating aggregated plot for {algorithm}...")

        # Filter data for this algorithm
        algo_data = results_df[results_df['algorithm'] == algorithm]

        # Plot 1: Average RPA across datasets for each strategy
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # Exclude 100% sampling rate
        data = algo_data[algo_data['sampling_rate'] != 100]

        # Group by strategy and sampling rate, average across datasets only
        avg_rpa = data.groupby(['strategy', 'sampling_rate']).agg({
            'precision_rpa': 'mean',
            'ndcg_rpa': 'mean',
            'mrr_rpa': 'mean',
            'recall_rpa': 'mean'
        }).reset_index()

        difficult_avg = avg_rpa[avg_rpa['strategy'] == 'difficult'].sort_values('sampling_rate')
        random_avg = avg_rpa[avg_rpa['strategy'] == 'random'].sort_values('sampling_rate')
        easy_avg = avg_rpa[avg_rpa['strategy'] == 'difficult_inverse'].sort_values('sampling_rate')

        # Precision RPA
        axes[0].plot(difficult_avg['sampling_rate'], difficult_avg['precision_rpa'],
                     marker='o', linewidth=2.5, markersize=8,
                     color=color_difficult, label='Difficult', linestyle='-')
        axes[0].plot(random_avg['sampling_rate'], random_avg['precision_rpa'],
                     marker='s', linewidth=2.5, markersize=8,
                     color=color_random, label='Random', linestyle='--')
        axes[0].plot(easy_avg['sampling_rate'], easy_avg['precision_rpa'],
                     marker='^', linewidth=2.5, markersize=8,
                     color=color_easy, label='Easiest', linestyle=':')
        axes[0].axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        axes[0].set_xlabel('Sampling Rate (%)', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Average RPA (%)', fontsize=12, fontweight='bold')
        axes[0].set_title(f'Precision@{CONFIG["eval_k"]} - Average RPA', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3, linestyle='--')
        axes[0].legend(fontsize=11, loc='best')

        # NDCG RPA
        axes[1].plot(difficult_avg['sampling_rate'], difficult_avg['ndcg_rpa'],
                     marker='o', linewidth=2.5, markersize=8,
                     color=color_difficult, label='Difficult', linestyle='-')
        axes[1].plot(random_avg['sampling_rate'], random_avg['ndcg_rpa'],
                     marker='s', linewidth=2.5, markersize=8,
                     color=color_random, label='Random', linestyle='--')
        axes[1].plot(easy_avg['sampling_rate'], easy_avg['ndcg_rpa'],
                     marker='^', linewidth=2.5, markersize=8,
                     color=color_easy, label='Easiest', linestyle=':')
        axes[1].axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        axes[1].set_xlabel('Sampling Rate (%)', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Average RPA (%)', fontsize=12, fontweight='bold')
        axes[1].set_title(f'NDCG@{CONFIG["eval_k"]} - Average RPA', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3, linestyle='--')
        axes[1].legend(fontsize=11, loc='best')

        # MRR RPA
        axes[2].plot(difficult_avg['sampling_rate'], difficult_avg['mrr_rpa'],
                     marker='o', linewidth=2.5, markersize=8,
                     color=color_difficult, label='Difficult', linestyle='-')
        axes[2].plot(random_avg['sampling_rate'], random_avg['mrr_rpa'],
                     marker='s', linewidth=2.5, markersize=8,
                     color=color_random, label='Random', linestyle='--')
        axes[2].plot(easy_avg['sampling_rate'], easy_avg['mrr_rpa'],
                     marker='^', linewidth=2.5, markersize=8,
                     color=color_easy, label='Easiest', linestyle=':')
        axes[2].axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        axes[2].set_xlabel('Sampling Rate (%)', fontsize=12, fontweight='bold')
        axes[2].set_ylabel('Average RPA (%)', fontsize=12, fontweight='bold')
        axes[2].set_title(f'MRR@{CONFIG["eval_k"]} - Average RPA', fontsize=14, fontweight='bold')
        axes[2].grid(True, alpha=0.3, linestyle='--')
        axes[2].legend(fontsize=11, loc='best')

        axes[3].plot(difficult_avg['sampling_rate'], difficult_avg['recall_rpa'],
                     marker='o', linewidth=2.5, markersize=8,
                     color=color_difficult, label='Difficult', linestyle='-')
        axes[3].plot(random_avg['sampling_rate'], random_avg['recall_rpa'],
                     marker='s', linewidth=2.5, markersize=8,
                     color=color_random, label='Random', linestyle='--')
        axes[3].plot(easy_avg['sampling_rate'], easy_avg['recall_rpa'],
                     marker='^', linewidth=2.5, markersize=8,
                     color=color_easy, label='Easiest', linestyle=':')
        axes[3].axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        axes[3].set_xlabel('Sampling Rate (%)', fontsize=12, fontweight='bold')
        axes[3].set_ylabel(f'Recall@{CONFIG["eval_k"]}', fontsize=12, fontweight='bold')
        axes[3].set_title(f'Recall@{CONFIG["eval_k"]} - Average RPA', fontsize=14, fontweight='bold')
        axes[3].grid(True, alpha=0.3, linestyle='--')
        axes[3].legend(fontsize=11, loc='best')

        plt.suptitle(f'{algorithm} - Average RPA Across All Datasets',
                     fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()

        # Save (one file per algorithm)
        filepath = os.path.join(CONFIG['plots_dir'], f'aggregated_rpa_{algorithm}.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"    Saved aggregated RPA plot: {filepath}")



# =============================================================================
# RESULTS SAVING/LOADING
# =============================================================================

def save_results(results_df, dataset_name=None, algorithm=None, filename=None):
    """
    Save results to CSV.

    Parameters:
    -----------
    results_df : pd.DataFrame
        Results to save
    dataset_name : str, optional
        Dataset name (for specific file)
    algorithm : str, optional
        Algorithm name (for specific file)
    filename : str, optional
        Custom filename
    """
    if filename:
        filepath = os.path.join(CONFIG['results_dir'], filename)
    elif dataset_name and algorithm:
        filepath = os.path.join(CONFIG['results_dir'], f'{dataset_name}_{algorithm}.csv')
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filepath = os.path.join(CONFIG['results_dir'], f'results_{timestamp}.csv')

    results_df.to_csv(filepath, index=False)
    print(f"    Saved results to: {filepath}")


def load_all_results():
    """
    Load all result CSV files from results directory.

    Returns:
    --------
    pd.DataFrame : Combined results
    """
    all_files = [f for f in os.listdir(CONFIG['results_dir']) if f.endswith('.csv')]

    if not all_files:
        return pd.DataFrame()

    dfs = []
    for file in all_files:
        filepath = os.path.join(CONFIG['results_dir'], file)
        df = pd.read_csv(filepath)
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def load_inter_file(dataset_name, data_path='dataset/'):
    """
    Load existing .inter file directly into a pandas DataFrame.
    Handles both explicit (with ratings) and implicit (no ratings) feedback datasets.

    Parameters:
    -----------
    dataset_name : str
        Name of the dataset
    data_path : str
        Path to dataset directory

    Returns:
    --------
    pd.DataFrame : Dataset with columns [user_id, item_id, rating, timestamp]
    """
    inter_file = os.path.join(data_path, dataset_name, f'{dataset_name}.inter')

    if not os.path.exists(inter_file):
        raise FileNotFoundError(f"Dataset file not found: {inter_file}")

    print(f"  Loading from: {inter_file}")

    # Read the .inter file (tab-separated, first row is header with type annotations)
    df = pd.read_csv(inter_file, sep='\t')

    # RecBole .inter files have headers like "user_id:token", "item_id:token", etc.
    # Remove the type annotations from column names
    df.columns = [col.split(':')[0] for col in df.columns]

    print(f"  Loaded {len(df):,} interactions")
    print(f"  Columns: {list(df.columns)}")

    # Normalize column names: map common alternative names to standard names
    column_mappings = {
        'artist_id': 'item_id',    # lastfm
        'movie_id': 'item_id',     # movielens variants
        'book_id': 'item_id',      # book datasets
        'product_id': 'item_id',   # e-commerce datasets
        'track_id': 'item_id',     # music datasets
        'song_id': 'item_id',      # music datasets
        'student_id': 'user_id',   # educational datasets (KDD2010, etc.)
        'problem_hierarchy': 'item_id',  # educational datasets (KDD2010)
        'anonymous_user_id': 'user_id',  # yahoo-music
        'time_start': 'timestamp',       # Twitch-100k (start of the watching session)
    }

    for old_name, new_name in column_mappings.items():
        if old_name in df.columns and new_name not in df.columns:
            print(f"  Mapping '{old_name}' → '{new_name}'")
            df = df.rename(columns={old_name: new_name})

    # Ids read with mixed types (e.g. RateBeer: 336 and '336') would count as different
    # items here but as one token in RecBole: make every id column a string column.
    for col in ['user_id', 'item_id']:
        if col in df.columns and df[col].dtype == object:
            df[col] = df[col].astype(str)

    # Handle implicit feedback datasets (no rating column)
    if 'rating' not in df.columns:
        print(f"  No rating column found - treating as implicit feedback (all ratings = 1.0)")
        df['rating'] = 1.0

    # Handle missing timestamp (use sequential order). Such datasets get a random
    # hold-out (holdout_mode), and the Temporal strategy is not run on them.
    if 'timestamp' not in df.columns:
        print(f"  No timestamp column found - using sequential order")
        df['timestamp'] = range(len(df))

    # Ensure rating is numeric
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')

    # Remove rows with NaN or infinite ratings (prevents SVD failures)
    n_before = len(df)
    df = df[df['rating'].notna() & np.isfinite(df['rating'])]
    n_removed = n_before - len(df)
    if n_removed > 0:
        print(f"  Removed {n_removed:,} rows with NaN/infinite ratings")

    # Ensure we have all required columns
    required_cols = ['user_id', 'item_id', 'rating', 'timestamp']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns after processing: {missing_cols}")

    return df


# =============================================================================
# MAIN ORCHESTRATION
# =============================================================================

def main():
    """
    Main function to orchestrate all experiments.
    """
    print("=" * 80)
    print("Multi-Dataset RS Experiment Script with Relative Performance Analysis")
    print("=" * 80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Setup
    print("Setting up...")
    setup_directories()
    np.random.seed(CONFIG['random_seed'])
    init_seed(CONFIG['random_seed'], True)
    print()

    # Print configuration
    print("Configuration:")
    print(f"  Datasets: {CONFIG['datasets']}")
    print(f"  Algorithms: {CONFIG['algorithms']}")
    print(f"  Sampling rates: {CONFIG['sampling_rates']}")
    print(f"  Strategies: {CONFIG['strategies']}")
    print(f"  Evaluation: {CONFIG['eval_k']}")
    print()

    # Run experiments
    all_results = []

    for dataset_name in CONFIG['datasets']:
        print(f"{'=' * 80}")
        print(f"Processing dataset: {dataset_name}")
        print(f"{'=' * 80}")

        # Load dataset from existing .inter file
        print(f"Loading {dataset_name}...")
        df = load_inter_file(dataset_name)

        # Preprocess
        print(f"Preprocessing...")
        # df = preprocess_data(
        #     df,
        #     min_r=CONFIG['min_ratings'],
        #     max_n=CONFIG['max_users'],
        #     min_total_ratings=CONFIG['min_total_ratings_per_user']
        # )

        df = preprocess_data_balanced(
            df,
            target_interactions=CONFIG['target_interactions'],
            min_r=CONFIG['min_ratings'],
            min_total_ratings=CONFIG['min_total_ratings_per_user'],
            min_items=CONFIG['min_items'],
        )


        n_users = df['user_id'].nunique()
        n_items = df['item_id'].nunique()
        n_ratings = len(df)
        sparsity = 1 - (n_ratings / (n_users * n_items))

        print(f"  Users: {n_users:,}")
        print(f"  Items: {n_items:,}")
        print(f"  Ratings: {n_ratings:,}")
        print(f"  Sparsity: {sparsity:.4f}")


        # Compute/load difficult ratings
        difficult_data = compute_difficult_ratings(df, dataset_name)


        # Run experiments for each algorithm
        for algorithm in CONFIG['algorithms']:
            print(f"  {'~' * 76}")
            print(f"  Algorithm: {algorithm}")
            print(f"  {'~' * 76}")

            results_df = run_experiments_for_dataset(
                dataset_name, algorithm, difficult_data
            )

            # Save results
            save_results(results_df, dataset_name, algorithm)
            all_results.append(results_df)

            # Calculate RPA
            results_df = calculate_rpa(results_df)

            # Generate plots
            print(f"    Generating visualizations...")
            plot_metrics(results_df, dataset_name, algorithm)
            plot_rpa(results_df, dataset_name, algorithm)
            print()

    # Aggregate results
    print(f"{'=' * 80}")
    print("Generating aggregated analysis...")
    print(f"{'=' * 80}")

    combined_results = pd.concat(all_results, ignore_index=True)
    combined_results = calculate_rpa(combined_results)

    # Save combined results
    save_results(combined_results, filename='all_results_summary.csv')

    # Generate aggregated plots
    plot_aggregated_comparison(combined_results)

    print()
    print(f"{'=' * 80}")
    print("Experiments completed successfully!")
    print(f"{'=' * 80}")
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    print("Results saved to:")
    print(f"  - CSV files: {CONFIG['results_dir']}")
    print(f"  - Plots: {CONFIG['plots_dir']}")
    print(f"  - Cache: {CONFIG['cache_dir']}")
    print()

    # Print summary statistics
    print("Summary Statistics:")
    print("-" * 80)
    for dataset in CONFIG['datasets']:
        for algorithm in CONFIG['algorithms']:
            data = combined_results[(combined_results['dataset'] == dataset) &
                                   (combined_results['algorithm'] == algorithm) &
                                   (combined_results['sampling_rate'] == 100)]

            if len(data) > 0:
                print(f"{dataset} - {algorithm}:")
                for strategy in CONFIG['strategies']:
                    strat_data = data[data['strategy'] == strategy]
                    if len(strat_data) > 0:
                        row = strat_data.iloc[0]
                        print(f"  {strategy:20s}: P@{CONFIG['eval_k']}={row['precision']:.4f}, "
                              f"NDCG@{CONFIG['eval_k']}={row['ndcg']:.4f}, "
                              f"MRR@{CONFIG['eval_k']}={row['mrr']:.4f}, "
                              f", Recall@{CONFIG['eval_k']}={row['recall']:.4f}")
                print()


if __name__ == '__main__':
    main()
