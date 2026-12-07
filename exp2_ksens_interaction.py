"""
EXPLORATORY, NOT PRE-SPECIFIED (requested 2026-12-07): interaction-level rank sensitivity.
AUC of SC and SVD-heldout for injected-noise detection at r = 0.2 (popularity-proportional noise),
for k in {10, 20, 50, 100, 200} (cap k <= min(n, m) / 4, as in the primary scores), on ml-1m, lastfm,
yelp2022, Amazon_Books, netflix. Reuses the injected files of Part A (same noisy matrices, same labels);
same procedure and seeds as exp2_scores.sc_and_svd_heldout. k = 50 must reproduce the Part A scores.
Run after Part A, at low priority:  nice -n 19 python exp2_ksens_interaction.py run  |  report
"""
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import exp2_scores as X

DS = ['ml-1m', 'lastfm', 'yelp2022', 'Amazon_Books', 'netflix']
KS = [10, 20, 50, 100, 200]
OUTD = X.OUT + 'ksens/'


def job(args):
    ds, k = args
    path = OUTD + f'{ds}__k{k}.pkl'
    if os.path.exists(path):
        return
    noisy = pd.read_pickle(X.OUT + f'injected/{ds}__pop_r20.pkl')
    X.K_MAX = k
    sc, ho = X.sc_and_svd_heldout(noisy[[c for c in X.SCORE_COLS if c in noisy.columns]].copy())
    pickle.dump(dict(SC=sc.to_numpy(), SVD_heldout=ho.to_numpy(), label=noisy.injected.to_numpy()), open(path, 'wb'))
    print(ds, k, flush=True)


def report():
    rows = []
    for ds in DS:
        part_a = pickle.load(open(X.OUT + f'scores/{ds}__pop_r20.pkl', 'rb'))
        for k in KS:
            r = pickle.load(open(OUTD + f'{ds}__k{k}.pkl', 'rb'))
            row = dict(dataset=ds, k=k, auc_SC=roc_auc_score(r['label'], r['SC']),
                       auc_SVD_heldout=roc_auc_score(r['label'], r['SVD_heldout']))
            if k == 50:
                row['max_abs_diff_vs_partA'] = max(np.abs(r['SC'] - part_a['scores'].SC.to_numpy()).max(),
                                                   np.abs(r['SVD_heldout'] - part_a['scores'].SVD_heldout.to_numpy()).max())
            rows.append(row)
    d = pd.DataFrame(rows)
    d['SC_minus_SVD_heldout'] = d.auc_SC - d.auc_SVD_heldout
    d.to_csv(X.OUT + 'ksens_interaction.csv', index=False)
    print('EXPLORATORY, NOT PRE-SPECIFIED. r = 0.2 popularity noise; AUC (higher score = noise).\n')
    print(d.to_markdown(index=False, floatfmt='.4f'))
    print('\n' + d.pivot(index='dataset', columns='k', values='SC_minus_SVD_heldout').round(4).to_markdown())


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        os.makedirs(OUTD, exist_ok=True)
        with Pool(2) as p:
            p.map(job, [(ds, k) for k in [50] + [k for k in KS if k != 50] for ds in DS], chunksize=1)
    else:
        report()
