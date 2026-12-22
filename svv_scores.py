"""
SVV scores (Zhang et al., "Shapley Value-driven Data Pruning for Recommender
Systems", KDD 2025) for one dataset, on the training split used by Experiment 2.

Uses the authors' code, cloned at run time (not copied into this repo):
    git clone --branch code https://github.com/Forrest-Stone/SVV.git external/SVV   # commit 43a55de
and runs in its own environment (Python 3.9, PyTorch 1.13):
    external/svv_env/bin/python svv_scores.py --dataset ml-1m --gpu 1

Pipeline (their default hyperparameters, see utils/argument_amazon.py and
scripts/svv_fastshap.py in their repo):
  1. global_train_df from cache/difficult_ratings_<dataset>_v5_per_user_temporal.pkl.
     The test interactions are never read.
  2. Binarised user x item training matrix (every interaction = 1).
  3. Base model = their BaseRecModel (items -> 50 -> items), their training loop:
     random input mask S, confidence-weighted MSE (weight_confidence 24), Adam
     lr 1e-3, weight decay 1e-3, batch 256, dropout 0.1, up to 200 epochs,
     evaluation every 5 epochs, early stop after 10 epochs without improvement,
     model selected on sum of Recall and NDCG at 5/10/20 (their evaluate_model).
  4. FastSHAP explainer (items -> 256 -> 256 -> items), their imputer and
     training call: additive normalisation, lr 1e-1, eff_lambda 0, batch 256,
     num_samples 32, max_epochs 300, validation_samples 32, 80/20 user split.
  5. score of (u, i) = Shapley value of item i in user u's row (higher = more
     valuable = kept first).

Deviations from their pipeline (all intended):
  a. No simulated noise is injected into the training matrix.
  b. Their model selection uses the test set. Here 10% of each user's training
     interactions (at least one when the user has two or more, none otherwise)
     are held out at random as validation for early stopping and model selection.
  c. After selecting the best epoch E on that validation split, the base model is
     retrained from the same seed on the full training matrix for E epochs, so
     that every training interaction is in the base model's input and gets a value.
     Their code explains the same matrix the base model was trained on.
  d. Ratings are binarised (their code does the same; stated because some of our
     datasets are explicit).
Datasets whose FastSHAP training split (80% of users) is smaller than the batch
size (256) are refused (exit code 3): their train loader uses drop_last=True, so
the explainer would take no training step and the scores would be those of an
untrained network.

Outputs:
  cache/external_scores/svv_<dataset>.csv    user_id, item_id, score (original ids)
  cache/external_scores/svv_<dataset>.json   timings, peak GPU memory, settings
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
SVV_DIR = os.path.join(ROOT, 'external', 'SVV', 'CDs')

# their defaults (utils/argument_amazon.py, scripts/svv_fastshap.py)
BASE = dict(lr=1e-3, weight_decay=1e-3, epoch=200, batch_size=256, drop_out=0.1,
            weight_confidence=24, early_stop_epoch=10, rec_k=20)
FASTSHAP = dict(lr=1e-1, eff_lambda=0, batch_size=256, num_samples=32, max_epochs=300,
                validation_samples=32)
VAL_SHARE = 0.1


def load_train(dataset, train_file=None):
    path = train_file or os.path.join(ROOT, 'cache', f'difficult_ratings_{dataset}_v5_per_user_temporal.pkl')
    with open(path, 'rb') as f:
        data = pickle.load(f)
    df = data['global_train_df'] if isinstance(data, dict) else data
    return df[['user_id', 'item_id']].copy(), path


def holdout(user_items, rng):
    """Per user, 10% of the items at random (at least one if the user has >= 2)."""
    train, val = [], []
    for items in user_items:
        items = np.array(items)
        n_val = int(round(VAL_SHARE * len(items)))
        if len(items) >= 2:
            n_val = max(1, n_val)
        else:
            n_val = 0
        perm = rng.permutation(len(items))
        val.append(items[perm[:n_val]].tolist())
        train.append(items[perm[n_val:]].tolist())
    return train, val


def to_csr(user_items, n_users, n_items):
    from scipy.sparse import csr_matrix
    rows = np.concatenate([np.full(len(it), u) for u, it in enumerate(user_items)])
    cols = np.concatenate([np.asarray(it, dtype=int) for it in user_items])
    return csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_users, n_items))


def train_base(X_csr, n_epochs, val_lists, device, seed, log):
    """Their base-model training loop. With val_lists: early stopping and selection on it."""
    import torch
    from copy import deepcopy
    from torch.utils.data import DataLoader
    from models.models import BaseRecModel
    from utils.evaluate_functions import evaluate_model

    torch.manual_seed(seed)
    np.random.seed(seed)
    n_users, n_items = X_csr.shape
    data = torch.tensor(X_csr.toarray(), dtype=torch.float32)
    loader = DataLoader(data, batch_size=BASE['batch_size'], shuffle=True, num_workers=8)
    model = BaseRecModel(n_users, n_items, BASE['drop_out']).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=BASE['lr'], weight_decay=BASE['weight_decay'])
    loss_func = torch.nn.MSELoss(reduction='none')
    best, best_epoch, best_model, history = 0, 0, deepcopy(model), []
    for epoch in range(1, n_epochs + 1):
        model.train()
        opt.zero_grad()
        for x in loader:
            x = x.to(device)
            S = torch.randint(2, x.shape).to(device)
            score = model.predict(x, S)
            w = 1 + x * BASE['weight_confidence']
            loss = (w * loss_func(score, x)).sum()
            loss.backward()
            opt.step()
            opt.zero_grad()
        if val_lists is not None and epoch % 5 == 0:
            model.eval()
            recall, ndcg = evaluate_model(np.array(val_lists, dtype=object), X_csr, BASE['rec_k'],
                                          model, device)
            history.append({'epoch': epoch, 'recall': recall, 'ndcg': ndcg})
            log(f"    epoch {epoch}: val Recall@5/10/20 {np.round(recall, 4)}  NDCG {np.round(ndcg, 4)}")
            if best < sum(recall) + sum(ndcg):
                best, best_epoch, best_model = sum(recall) + sum(ndcg), epoch, deepcopy(model)
            elif epoch - best_epoch > BASE['early_stop_epoch']:
                log(f"    early stop at epoch {epoch}")
                break
    if val_lists is None:
        return model, n_epochs, history
    return best_model, best_epoch, history


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--gpu', default='0', help='GPU index in PCI bus order (as nvidia-smi)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train-file', default=None,
                    help='pickled DataFrame (user_id, item_id) to score instead of the cached training '
                         'split; used by svv_sanity_checks.py for the planted-noise check')
    ap.add_argument('--tag', default=None, help='output name svv_<tag> (default: the dataset name)')
    args = ap.parse_args()
    tag = args.tag or args.dataset

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    sys.path[:0] = [SVV_DIR, os.path.join(SVV_DIR, 'scripts')]
    import torch
    import torch.nn as nn
    from sklearn.model_selection import train_test_split
    from fastshap import FastSHAP

    out_dir = os.path.join(ROOT, 'cache', 'external_scores')
    os.makedirs(out_dir, exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    device = torch.device('cuda')
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    df, cache_path = load_train(args.dataset, args.train_file)
    u_codes, users = pd.factorize(df['user_id'])
    i_codes, items = pd.factorize(df['item_id'])
    n_users, n_items = len(users), len(items)
    pairs = pd.DataFrame({'u': u_codes, 'i': i_codes}).drop_duplicates()
    user_items = pairs.groupby('u')['i'].apply(list).reindex(range(n_users)).tolist()
    log(f"{args.dataset}: {n_users} users x {n_items} items, {len(df)} training rows, "
        f"{len(pairs)} distinct (user, item) pairs; dense matrix {n_users * n_items * 4 / 2**20:.0f} MiB")
    n_explainer_train = n_users - int(np.ceil(0.2 * n_users))      # train_test_split(test_size=0.2)
    if n_explainer_train < FASTSHAP['batch_size']:
        # their FastSHAP train loader uses drop_last=True: no training step would be taken
        log(f"  SKIP: {n_explainer_train} users in the FastSHAP training split < batch size "
            f"{FASTSHAP['batch_size']}; with drop_last=True the explainer would not be trained")
        sys.exit(3)

    # 1. base model: select the epoch on a 10% per-user validation holdout
    rng = np.random.RandomState(args.seed)
    tr_lists, val_lists = holdout(user_items, rng)
    X_tr = to_csr(tr_lists, n_users, n_items)
    X_full = to_csr(user_items, n_users, n_items)
    log(f"  base model, stage 1: train on {X_tr.nnz} interactions, validate on "
        f"{sum(len(v) for v in val_lists)}")
    t0 = time.time()
    _, best_epoch, history = train_base(X_tr, BASE['epoch'], val_lists, device, args.seed, log)
    best_epoch = max(best_epoch, 5)
    log(f"  best epoch {best_epoch}; stage 2: retrain on all {X_full.nnz} interactions for {best_epoch} epochs")
    base_model, _, _ = train_base(X_full, best_epoch, None, device, args.seed, log)
    t_base = time.time() - t0
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad = False

    # 2. FastSHAP, as in their scripts/svv_fastshap.py
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = torch.tensor(X_full.toarray(), dtype=torch.float32)
    train, val_test = train_test_split(data, test_size=0.2, random_state=0)

    class Imputer:
        def __init__(self):
            self.num_players = n_items

        def __call__(self, x, S):
            predict_x = base_model.predict(x, S)
            value_f = (predict_x * x).sum(dim=1)
            y = value_f / torch.count_nonzero(x, dim=1)
            return y.unsqueeze(-1)

    explainer = nn.Sequential(
        nn.Linear(n_items, 256), nn.ReLU(inplace=True),
        nn.Linear(256, 256), nn.ReLU(inplace=True),
        nn.Linear(256, n_items)).to(device)
    fastshap = FastSHAP(explainer, Imputer(), normalization='additive', link='none')
    t0 = time.time()
    fastshap.train(train, val_test, lr=FASTSHAP['lr'], eff_lambda=FASTSHAP['eff_lambda'],
                   batch_size=FASTSHAP['batch_size'], num_samples=FASTSHAP['num_samples'],
                   max_epochs=FASTSHAP['max_epochs'], validation_samples=FASTSHAP['validation_samples'],
                   verbose=False)
    values = fastshap.shap_values(data).squeeze()
    t_shap = time.time() - t0

    # 3. one value per training interaction
    score = values[pairs['u'].to_numpy(), pairs['i'].to_numpy()]
    out = pd.DataFrame({'user_id': users[pairs['u'].to_numpy()], 'item_id': items[pairs['i'].to_numpy()],
                        'score': score})
    csv_path = os.path.join(out_dir, f'svv_{tag}.csv')
    out.to_csv(csv_path, index=False)

    meta = {
        'dataset': args.dataset, 'source_cache': os.path.relpath(cache_path, ROOT),
        'svv_commit': '43a55de', 'seed': args.seed, 'n_users': n_users, 'n_items': n_items,
        'n_train_rows': len(df), 'n_pairs': len(pairs), 'n_val_holdout': sum(len(v) for v in val_lists),
        'best_epoch': best_epoch, 'val_history': history,
        'time_base_model_s': t_base, 'time_fastshap_s': t_shap, 'time_total_s': time.time() - t_start,
        'peak_gpu_mem_mib': torch.cuda.max_memory_allocated() / 2**20,
        'base_hparams': BASE, 'fastshap_hparams': FASTSHAP, 'val_share': VAL_SHARE,
        'score_nan': int(np.isnan(score).sum()),
    }
    with open(os.path.join(out_dir, f'svv_{tag}.json'), 'w') as f:
        json.dump(meta, f, indent=1, default=float)
    log(f"  wrote {csv_path}: {len(out)} scores, base {t_base:.0f}s, FastSHAP {t_shap:.0f}s, "
        f"peak GPU {meta['peak_gpu_mem_mib']:.0f} MiB, NaN scores {meta['score_nan']}")


if __name__ == '__main__':
    main()
