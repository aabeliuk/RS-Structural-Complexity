import json, glob, numpy as np, pandas as pd
import sys; sys.path.insert(0, '.')
from exp1_study import ADDITIONS, FAMILY, MODELS
T = ['lastfm__b400k_s0', 'GoodReads__b400k_s1', 'DianPing__b400k_s1']
runs = pd.DataFrame([json.load(open(f)) for f in glob.glob('results/exp1_study/runs_timing/*.json')])
runs = runs[runs.instance.isin(T)]
inst = pd.read_csv('results/exp1_study/instances.csv')
st = inst[~inst.excluded & inst.arm.isin(['study', 'arm1'])].copy()
it = st.set_index('instance').loc[T]
ok = [m for m in MODELS if ((runs.model == m) & (runs.status == 'success')).sum() == 3]
print('surviving', len(ok), ok)
tab = runs.pivot(index='model', columns='instance', values='seconds')[T].reindex(MODELS)
st_ = runs.pivot(index='model', columns='instance', values='status')[T].reindex(MODELS)
for m in MODELS:   # timeouts have no json: mark
    for i in T:
        if pd.isna(st_.loc[m, i]): st_.loc[m, i] = 'timeout'; tab.loc[m, i] = 2700
x = it['items'].to_numpy(); r0 = it['rows'].to_numpy()
def est(m, items, rows):
    y = tab.loc[m, T].to_numpy(float)
    o = np.argsort(x); xs, ys = x[o], y[o]
    if items <= xs[-1]: t = np.interp(items, xs, ys)
    else: t = ys[-1] + (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]) * (items - xs[-1])
    return min(t * max(rows / 400_000, 1.0) if True else t, 5400)
groups = {'main (20 datasets)': st[(st.arm == 'study') & ~st.dataset.isin(ADDITIONS)],
          'additions (7)': st[(st.arm == 'study') & st.dataset.isin(ADDITIONS)],
          'arm 1 (full size)': st[st.arm == 'arm1']}
out = {}
for g, d in groups.items():
    tot = sum(est(m, a, b) for _, row in d.iterrows() for m in ok for a, b in [(row['items'], row['rows'])])
    capped = sum(est(m, a, b) >= 5400 for _, row in d.iterrows() for m in ok for a, b in [(row['items'], row['rows'])])
    out[g] = tot
    print(f"{g}: {len(d)} instances, {len(d)*len(ok)} runs, {tot/3600:.1f} GPU-h, ~{tot/3600/2:.1f} h on 2 GPUs, runs at the 90-min cap: {capped}")
print(tab.assign(family=[FAMILY[m] for m in MODELS]).round(0).astype({t: 'Int64' for t in T}).to_string())
print(st_.to_string())
print('items', dict(zip(T, x)), 'max items main', st[(st.arm=='study')&~st.dataset.isin(ADDITIONS)]['items'].max(), 'arm1 max rows', st[st.arm=='arm1'].rows.max(), st[st.arm=='arm1']['items'].max())
