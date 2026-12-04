"""
Summary of the sampling pilot (results/exp1_rerun/sampling_pilot/<dataset>/), part 2
(k-core + user sampling to an interaction budget): per variant, mean over seeds of users,
items, rows, interactions per user, most-popular NDCG@10 / Recall@10, and per model
NDCG@10, Recall@10, NDCG@10 relative to most-popular, and wall time per run.
Usage: python sampling_pilot_report.py ml-1m yelp2022 anime Amazon_Books
"""
import glob
import json
import sys

import pandas as pd

MODELS = ['LightGCN', 'EASE', 'BPR', 'ItemKNN']


def report(ds):
    d = f'results/exp1_rerun/sampling_pilot/{ds}/'
    try:
        sp = pd.read_csv(d + 'splits_kcore.csv').drop_duplicates('variant', keep='last')
    except FileNotFoundError:
        return None
    runs = pd.DataFrame([json.load(open(f)) for f in glob.glob(d + '*core_*__*.json')])
    runs = runs[runs.status == 'success'] if len(runs) else runs
    sp['group'] = sp.variant.str.replace(r'_s\d+$', '', regex=True)
    rows = []
    for g, x in sp.groupby('group', sort=False):
        row = dict(dataset=ds, variant=g, seeds=len(x), users=x.users.mean(), items=x.n_items.mean(), rows=x.rows.mean(),
                   inter_per_user=x.inter_per_user.mean(), mostpop_ndcg=x.mostpop_ndcg.mean(),
                   mostpop_recall=x.mostpop_recall.mean())
        r = runs[runs.variant.str.replace(r'_s\d+$', '', regex=True) == g] if len(runs) else runs
        for m in MODELS:
            y = r[r.model == m] if len(r) else r
            if len(y):
                row.update({f'{m}_ndcg': y.ndcg.mean(), f'{m}_recall': y.recall.mean(),
                            f'{m}_vs_mostpop': y.ndcg.mean() / row['mostpop_ndcg'], f'{m}_seconds': y.seconds.mean(),
                            f'{m}_n': len(y)})
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    t = pd.concat([x for x in (report(ds) for ds in sys.argv[1:]) if x is not None], ignore_index=True)
    t.to_csv('results/exp1_rerun/sampling_pilot/summary_kcore.csv', index=False)
    pd.set_option('display.width', 250)
    for _, r in t.iterrows():
        print(f"\n{r.dataset} {r.variant} ({r.seeds} seeds): users {r.users:.0f}, items {r['items']:.0f}, "
              f"rows {r.rows:.0f}, inter/user {r.inter_per_user:.1f}; most-popular NDCG@10 {r.mostpop_ndcg:.4f} "
              f"Recall@10 {r.mostpop_recall:.4f}")
        for m in MODELS:
            if f'{m}_ndcg' in r and pd.notna(r.get(f'{m}_ndcg')):
                print(f"  {m:9s} NDCG@10 {r[f'{m}_ndcg']:.4f}  Recall@10 {r[f'{m}_recall']:.4f}  "
                      f"x most-popular {r[f'{m}_vs_mostpop']:.2f}  {r[f'{m}_seconds']:.0f}s/run  (n={r[f'{m}_n']:.0f})")
            else:
                print(f"  {m:9s} not run")
