"""
Sanity check: the Experiment 1 rerun pipeline on the full ml-1m (no 100k sampling).
Same steps as exp1_rerun.py: duplicates dropped keeping the latest, per-user 80/10/10
temporal split (RecBole rounding, seeded tie-break), fixed catalog, exact most-popular
reference, RecBole defaults with early stopping on validation NDCG@10 (max 100 epochs,
patience 10), EASE reg_weight from {50, 250, 1000} on validation.
Output: results/exp1_rerun/ml1m_full/ (one JSON per model + summary.csv)
"""
import json
import os
import time

import numpy as np
import pandas as pd

import exp1_rerun as E
import run_experiments as rx

OUT = 'results/exp1_rerun/ml1m_full/'
MODELS = ['BPR', 'CDAE', 'DMF', 'ItemKNN', 'LightGCN', 'MultiDAE', 'NeuMF', 'RecVAE', 'SGL', 'EASE']


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv('dataset/ml-1m/ml-1m.inter', sep='\t')
    df.columns = [c.split(':')[0] for c in df.columns]
    df['user_id'] = df.user_id.astype(str)
    df['item_id'] = df.item_id.astype(str)
    tr, va, te, info = E.split(df[['user_id', 'item_id', 'rating', 'timestamp']])
    items, full = rx.catalog_and_full_users(tr, te, va)
    if full:
        tr, va, te = [x[~x.user_id.isin(full)] for x in (tr, va, te)]
    mp = E.most_popular_reference(tr, va, te, items)
    print(f"ml-1m full: {tr.user_id.nunique()} users, {len(items)} items, train/valid/test "
          f"{len(tr)}/{len(va)}/{len(te)}, duplicates {info['duplicates_dropped']}, "
          f"users dropped (whole catalog) {len(full)}", flush=True)
    print(f"most-popular: NDCG@10 {mp['ndcg']:.4f}, Recall@10 {mp['recall']:.4f}", flush=True)
    rx.CONFIG['epochs'] = E.MAX_EPOCHS
    rows = [dict(model='most-popular', ndcg=mp['ndcg'], recall=mp['recall'], precision=mp['precision'],
                 mrr=mp['mrr'], status='reference')]
    for m in MODELS:
        path = OUT + f'{m}.json'
        if os.path.exists(path):
            r = json.load(open(path))
        else:
            t0 = time.time()
            r = rx.run_single_experiment(tr, te, m, 'full', 100, len(tr), catalog_df=tr, valid_df=va)
            r = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in r.items()}
            r['seconds'] = time.time() - t0
            with open(path, 'w') as f:
                json.dump(r, f, indent=1, default=str)
        print(f"  {m}: {r['status']} NDCG@10 {r.get('ndcg', float('nan')):.4f} Recall@10 "
              f"{r.get('recall', float('nan')):.4f} best_epoch {r.get('best_epoch')} "
              f"{r.get('seconds', 0):.0f}s {r.get('error', '')}", flush=True)
        rows.append(dict(model=m, **{k: r.get(k) for k in ['ndcg', 'recall', 'precision', 'mrr', 'best_epoch',
                                                             'valid_ndcg10', 'seconds', 'status']}))
    pd.DataFrame(rows).to_csv(OUT + 'summary.csv', index=False)


if __name__ == '__main__':
    main()
