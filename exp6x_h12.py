"""
Experiment 6 extension (EXP6_DESIGN.md, 556e988), Step 4: H12 on the 10 added datasets.
  stage    raw file -> user_id/item_id[/rating][/timestamp] token file, with the column renames and the MIND clicked-only
           filter of exp1_study.load (rows otherwise unchanged; no dedup, as the sampler read raw files)
  sample   RS_Benchmark/sample_dense.create_interaction_based_subsamples, imported, not modified: 100,000 target,
           3 draws, base seed 42, min_items_per_user 4 (RS_Benchmark/test.yaml, test_100_TO.yaml)
  check    the same call on ml-1m must reproduce dataset_sampled_100k/ml-1m_sample1 (row multiset)
  prepare / train   exp1_rerun.prepare / train with every output path redirected to results/exp6/ext30/h12/
           (results/exp1_rerun is not touched); models: the 9-model best-of set of exp1_relative (BEST_SET)
  metric   exp5.metric_df on each sample's training file
  python exp6x_h12.py stage|sample|check|prepare|train|metric [datasets]
"""
import glob
import importlib.util
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath('.')
ADDED = ['gowalla', 'foursquare_TKY', 'tmall-buy', 'retailrocket-view', 'ta-feng', 'mind', 'Amazon_Electronics',
         'KGRec-music', 'Amazon_Clothing_Shoes_and_Jewelry', 'Alibaba-iFashion']
OUT = 'results/exp6/ext30/h12/'
STAGE = os.environ.get('H12_STAGE', '/tmp/claude-1136/-home-aabeliuk-RS-Structural-Complexity/fd0f0eee-ed4e-5acb-8c34-8003c51161e0/scratchpad/stage')
SAMPLES = 'dataset_sampled_100k_added'
RENAME = {'ta-feng': {'customer_id': 'user_id', 'product_id': 'item_id', 'transaction_date': 'timestamp'},
          'foursquare_TKY': {'venue_id': 'item_id'}, 'retailrocket-view': {'visitor_id': 'user_id'}}


def sampler():
    spec = importlib.util.spec_from_file_location('sample_dense', os.path.join(ROOT, 'RS_Benchmark/sample_dense.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.create_interaction_based_subsamples


def stage(d):
    dst = f'{STAGE}/dataset/{d}/{d}.inter'
    if os.path.exists(dst):
        return
    df = pd.read_csv(f'dataset/{d}/{d}.inter', sep='\t', dtype=str)
    df.columns = [c.split(':')[0] for c in df.columns]
    df = df.rename(columns=RENAME.get(d, {}))
    if d == 'mind':
        df = df[pd.to_numeric(df.label) == 1]
    cols = ['user_id', 'item_id'] + [c for c in ('rating', 'timestamp') if c in df.columns]
    df = df[cols]
    df.columns = [c + (':token' if c in ('user_id', 'item_id') else ':float') for c in cols]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    df.to_csv(dst, sep='\t', index=False)
    print('staged', d, len(df), cols, flush=True)


def sample(d, out_dir):
    if len(glob.glob(f'{out_dir}/{d}_sample*/*.inter')) == 3:
        return
    cwd = os.getcwd()
    os.makedirs(f'{STAGE}/work', exist_ok=True)
    os.chdir(f'{STAGE}/work')                        # the sampler reads ../dataset/<name>/<name>.inter
    try:
        sampler()(d, 100000, 3, base_seed=42, min_items_per_user=4, output_dir=os.path.join(ROOT, out_dir))
    finally:
        os.chdir(cwd)


def check():
    src = f'{STAGE}/dataset/ml-1m'
    os.makedirs(src, exist_ok=True)
    if not os.path.exists(f'{src}/ml-1m.inter'):
        os.symlink(os.path.join(ROOT, 'dataset/ml-1m/ml-1m.inter'), f'{src}/ml-1m.inter')
    out = f'{STAGE}/check'
    cwd = os.getcwd(); os.makedirs(f'{STAGE}/work', exist_ok=True); os.chdir(f'{STAGE}/work')
    try:
        sampler()('ml-1m', 100000, 1, base_seed=42, min_items_per_user=4, output_dir=out)
    finally:
        os.chdir(cwd)
    a = pd.read_csv(f'{out}/ml-1m_sample1/ml-1m_sample1.inter', sep='\t', dtype=str)
    b = pd.read_csv('dataset_sampled_100k/ml-1m_sample1/ml-1m_sample1.inter', sep='\t', dtype=str)
    key = lambda x: x.sort_values(list(x.columns)).reset_index(drop=True)
    same_cols = list(a.columns) == list(b.columns)
    print('columns equal', same_cols, '| rows', len(a), len(b), '| row multiset equal', same_cols and key(a).equals(key(b)))


def rerun_module():
    import exp1_rerun as E
    E.SRC, E.OUT = SAMPLES, OUT
    E.SPLITS, E.RUNS = OUT + 'splits/', OUT + 'runs/'
    orig = E.structural

    def structural(tr):          # fixed column set: the recency variant exists only with timestamps (not used by H12)
        out = orig(tr)
        for c in ['sc_rmse_raw_binary_recency', 'svd_rmse_binary_recency', 'sc_rmse_norm_binary_recency',
                  'd_spec_binary_recency', 'binary_recency_identical']:
            out.setdefault(c, np.nan)
        return out
    E.structural = structural
    return E


def names(dss):
    return sorted(os.path.basename(p) for d in dss for p in glob.glob(f'{SAMPLES}/{d}_sample*'))


if __name__ == '__main__':
    cmd, dss = sys.argv[1], (sys.argv[2:] or ADDED)
    os.makedirs(OUT, exist_ok=True)
    if cmd == 'stage':
        for d in dss:
            stage(d)
    elif cmd == 'sample':
        for d in dss:
            stage(d); sample(d, SAMPLES)
            os.remove(f'{STAGE}/dataset/{d}/{d}.inter')      # staging copy only (scratch disk)
    elif cmd == 'check':
        check()
    elif cmd == 'prepare':
        rerun_module().prepare(names(dss))
    elif cmd == 'train':
        E = rerun_module()
        E.train(names(dss), ['BPR', 'CDAE', 'DMF', 'ItemKNN', 'LightGCN', 'MultiDAE', 'NeuMF', 'RecVAE', 'SGL'])
    elif cmd == 'metric400':     # as exp5.tasks/job for the 20 main: metric on every 400k instance (seeds 0-2)
        import exp5
        os.makedirs(OUT + 'metric400', exist_ok=True)
        for d in dss:
            for f in sorted(glob.glob(f'results/exp1_study/splits/{d}__b400k_s*.pkl')):
                p = OUT + 'metric400/' + os.path.basename(f).replace('.pkl', '.json')
                if os.path.exists(p):
                    continue
                tr = pickle.load(open(f, 'rb'))['train']
                m, v, k = exp5.metric_df(tr)
                json.dump(dict(kind='400k', dataset=d, file=f, metric=m, draws=v, k=k, n_train=len(tr)), open(p, 'w'))
                print(os.path.basename(f), flush=True)
    elif cmd == 'metric':
        import exp5
        os.makedirs(OUT + 'metric', exist_ok=True)
        for n in names(dss):
            p = OUT + f'metric/{n}.json'
            if os.path.exists(p):
                continue
            tr = pickle.load(open(OUT + f'splits/{n}.pkl', 'rb'))['train']
            m, v, k = exp5.metric_df(tr)
            json.dump(dict(kind='100k', dataset=n.rsplit('_sample', 1)[0], instance=n, metric=m, draws=v, k=k, n_train=len(tr)), open(p, 'w'))
            print(n, m, flush=True)
