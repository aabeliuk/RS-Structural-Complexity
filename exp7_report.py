"""
Experiment 7 report (EXP7_DESIGN.md, 05868de). 10 added from results/exp7/; 20 main from the stored Experiment 3 results
(results/exp3/readout_values.csv k = 50, results/exp3/ease_targets.csv), not recomputed.
  python exp7_report.py   (writes results/exp7/report.md body to stdout, CSVs to results/exp7/)
"""
import glob
import itertools
import json
import pickle

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import exp5
import exp7

MAIN, ADDED = exp5.MAIN, exp7.ADDED
LEVELS = ['0', '0.1', '0.25', '0.5', '0.75', '1']
MEAS = {'SC_rank': ('SC_rank (corrected, log ratio to popularity)', +1),
        'plain_log': ('rank-based uncorrected (plain, log ratio)', +1),
        'pop_raw': ('popularity recovery (R1mic of popularity)', -1),
        'sc_rmse_raw': ('raw RMSE_SC', -1),
        'svd_rmse': ('in-sample SVD error (SVD RMSE)', -1),
        'sc_rmse_norm': ('normalised RMSE_SC', -1),
        'd_spec': ('d_spec', +1)}


def boot(v):
    v = np.asarray(v, float)
    m = v[np.random.RandomState(0).randint(0, len(v), size=(2000, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def signflip_p(v):
    v = np.asarray(v, float)
    obs = v.mean()
    means = np.array([(np.array(s) * v).mean() for s in itertools.product([1, -1], repeat=len(v))])
    return float((means >= obs - 1e-12).mean())


def added():
    from exp1_study import refs
    inst = pd.read_csv('results/exp1_study/instances.csv').set_index('instance')
    rows, checks = [], []
    for ds in ADDED:
        j = json.load(open(exp7.OUT + f'{ds}.json'))
        sp = pickle.load(open(f'results/exp1_study/splits/{ds}__b400k_s0.pkl', 'rb'))
        for q in LEVELS:
            v = j['levels'][q]
            D = pd.DataFrame(v['readout_draws'])
            if q == '0':
                ease = json.load(open(f'results/exp1_study/runs/{ds}__b400k_s0__EASE.json'))
            else:
                f = exp7.RUNS + f"{ds}__q{q if q != '1' else 1}__EASE.json"
                ease = json.load(open(f)) if glob.glob(f) else {}
            tr = pd.read_pickle(exp7.OUT + f'rewired/{ds}__q{q}.pkl')
            mp = refs(tr, sp['valid'], sp['test'], sp['items'], 10)['mostpop_test_ndcg@10']
            e = ease.get('test_ndcg@10', np.nan)
            rows.append(dict(dataset=ds, group='added', q=float(q), retained_share=v['retained_share'],
                             SC_rank=np.log(D.corrected / D['pop']).mean(), plain_log=np.log(D.plain / D['pop']).mean(),
                             pop_raw=D['pop'].mean(), sc_rmse_raw=v['sc_rmse_raw'], svd_rmse=v['svd_rmse'],
                             sc_rmse_norm=v['sc_rmse_norm'], d_spec=v['d_spec'], ease_ndcg10=e, mostpop_ndcg10=mp,
                             gain=np.log(e / mp), ease_seconds=ease.get('seconds', np.nan),
                             predictor_seconds=v['predictor_seconds'], readout_seconds=v['readout_seconds']))
        z, o = j['levels']['0'], j['levels']['1']
        st = inst.loc[f'{ds}__b400k_s0']
        ph = json.load(open(f'results/exp4/phase2/{ds}.json'))['predictors_null']
        checks.append(dict(dataset=ds, sc_rank_q0_vs_stored=abs(rows[-6]['SC_rank'] - exp5.stored_metric(ds)),
                           sc_rmse_norm_q0_vs_instances=abs(z['sc_rmse_norm'] - st.sc_rmse_norm_binary),
                           d_spec_q0_vs_instances=abs(z['d_spec'] - st.d_spec_binary),
                           predictors_q1_vs_phase2_null=max(abs(o[k] - ph[k]) for k in ['sc_rmse_norm', 'd_spec', 'svd_rmse', 'sc_rmse_raw']),
                           q1_equals_phase2_null=j['q1_equals_phase2_null'], rewire_seconds=j['rewire_seconds'],
                           measurement_seconds=j['seconds'] - j['rewire_seconds']))
    return pd.DataFrame(rows), pd.DataFrame(checks).set_index('dataset')


def main20():
    R = pd.read_csv('results/exp3/readout_values.csv')
    R = R[R.k.astype(str) == '50'].rename(columns={'corrected_log': 'SC_rank'})
    E = pd.read_csv('results/exp3/ease_targets.csv').rename(columns={'t_ndcg@10': 'gain', 'ndcg@10': 'ease_ndcg10',
                                                                     'mp_ndcg@10': 'mostpop_ndcg10'})
    X = R[['dataset', 'q', 'SC_rank', 'plain_log', 'pop_raw']].merge(
        E[['dataset', 'q', 'gain', 'ease_ndcg10', 'mostpop_ndcg10', 'sc_rmse_raw', 'svd_rmse', 'sc_rmse_norm', 'd_spec']],
        on=['dataset', 'q'])
    ret = {d: {float(q): v['retained_share'] for q, v in json.load(open(f'results/exp3/{d}.json'))['levels'].items()} for d in MAIN}
    X['retained_share'] = [ret[d][q] for d, q in zip(X.dataset, X.q)]
    X['group'] = 'main'
    assert len(X) == 120
    chk = max(abs(X[(X.dataset == d) & (X.q == 0)].SC_rank.iloc[0] - exp5.stored_metric(d)) for d in MAIN)
    return X, chk


def within(X, col):
    return X.groupby('dataset').apply(lambda x: spearmanr(x[col], x['gain'])[0])


def main():
    A, C = added()
    M, chk20 = main20()
    X = pd.concat([M, A], ignore_index=True)
    sets = [('20 main', MAIN), ('10 added', ADDED), ('30 pooled', MAIN + ADDED)]
    print('# Experiment 7: rewiring on the 10 added datasets (EXP7_DESIGN.md, 05868de)\n')
    print('## Alignment and invariants (10 added)\n')
    print('Invariants asserted for every rewired file (per-user and per-item counts, no duplicates, no train/valid/test overlap, '
          'same row index, item popularity ranking); q = 1 identical to the Phase 2 null.')
    print(f'20 main: stored Exp 3 SC_rank at q = 0 vs exp5 stored SC_rank, max |diff| {chk20:.1e}.\n')
    print(C.drop(columns=['rewire_seconds', 'measurement_seconds']).to_markdown(floatfmt='.1e'))
    print('\n## Share of the original training interactions retained\n')
    print(X.pivot_table(index='dataset', columns='q', values='retained_share').loc[MAIN + ADDED].round(4).to_markdown())
    n_missing = A.gain.isna().sum()
    print(f'\nEASE runs missing: {n_missing}' + (' (' + ', '.join(f'{d} q={q}' for d, q in A[A.gain.isna()][['dataset', 'q']].values) + ')' if n_missing else ''))

    print('\n## H16 (confirmatory, 10 added): within-dataset Spearman(SC_rank, gain) over the six levels\n')
    r = within(A, 'SC_rank').reindex(ADDED)
    r16 = r.fillna(0.0)
    m, lo, hi = boot(r16)
    p = signflip_p(r16)
    print(f'Mean {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (bootstrap 95% CI, 2,000, seed 0); positive on {(r16 > 0).sum()}/10; '
          f'one-sided exact sign-flip p = {p:.4g} (2^10 assignments); undefined correlations set to 0: {int(r.isna().sum())}. '
          f'H16 {"supported" if p < 0.05 else "not supported"} (criterion p < 0.05).\n')
    print(r.round(3).to_frame('rho(SC_rank, gain)').to_markdown())
    for lab, ds in sets[::2]:
        rr = within(X[X.dataset.isin(ds)], 'SC_rank').fillna(0)
        a, l_, h_ = boot(rr)
        print(f'\n{lab} (exploratory): {a:+.3f} [{l_:+.3f}, {h_:+.3f}], positive on {(rr > 0).sum()}/{len(rr)}', end='')
    print('\n\n## Rewiring readout: every measure, 20 / 10 / 30\n')
    print('rho = mean within-dataset Spearman with the gain (6 levels) [bootstrap 95% CI over datasets]; expected = datasets '
          'with the expected sign / datasets with a defined correlation; shift = mean over datasets of (value(q = 1) - '
          'value(q = 0)) / SD, SD = between-dataset SD (ddof 1) of the q = 0 values over the datasets of the same column '
          '(20, 10 or 30).\n')
    rows = []
    for k, (lab, sign) in MEAS.items():
        row = {'measure': lab, 'expected sign': '+' if sign > 0 else '-'}
        for sl, ds in sets:
            Y = X[X.dataset.isin(ds)]
            rr = within(Y, k).dropna()
            a, l_, h_ = boot(rr)
            q0 = Y[Y.q == 0].set_index('dataset')[k]; q1 = Y[Y.q == 1].set_index('dataset')[k]
            row[f'{sl}: rho'] = f'{a:+.3f} [{l_:+.3f}, {h_:+.3f}]'
            row[f'{sl}: expected'] = f'{int((np.sign(rr) == sign).sum())}/{len(rr)}'
            row[f'{sl}: shift'] = round(((q1 - q0) / q0.std(ddof=1)).mean(), 2)
        rows.append(row)
    T = pd.DataFrame(rows)
    print(T.to_markdown(index=False))
    T.to_csv(exp7.OUT + 'readout_table.csv', index=False)
    print('\nGain against q (does the gain fall with rewiring?), within-dataset Spearman(q, gain):')
    for sl, ds in sets:
        rr = X[X.dataset.isin(ds)].groupby('dataset').apply(lambda x: spearmanr(x.q, x.gain)[0]).dropna()
        a, l_, h_ = boot(rr)
        print(f'  {sl}: {a:+.3f} [{l_:+.3f}, {h_:+.3f}], negative on {(rr < 0).sum()}/{len(rr)}')
    print('\n## Per-dataset curves (10 added): SC_rank and EASE gain against q\n')
    for v in ['SC_rank', 'gain']:
        print(f'{v}:\n')
        print(A.pivot(index='dataset', columns='q', values=v).loc[ADDED].round(3).to_markdown() + '\n')
    cols = ['dataset', 'group', 'q', 'retained_share', 'SC_rank', 'gain', 'ease_ndcg10', 'mostpop_ndcg10', 'plain_log', 'pop_raw',
            'sc_rmse_raw', 'svd_rmse', 'sc_rmse_norm', 'd_spec']
    X[cols].sort_values(['group', 'dataset', 'q'], ascending=[False, True, True]).to_csv(exp7.OUT + 'curves_30.csv', index=False)
    print('Curves for the 30 datasets: results/exp7/curves_30.csv\n')
    print('## Wall-clock (10 added)\n')
    W = C[['rewire_seconds', 'measurement_seconds']].join(A[A.q > 0].groupby('dataset').ease_seconds.agg(['sum', 'max'])
                                                         .rename(columns={'sum': 'EASE total s (5 runs)', 'max': 'EASE max s'}))
    print(W.round(0).to_markdown())
    print(f'\nTotals: rewiring {C.rewire_seconds.sum() / 3600:.2f} h, predictors + readout {C.measurement_seconds.sum() / 3600:.2f} h, '
          f'EASE {A.ease_seconds[A.q > 0].sum() / 3600:.2f} h (sums of per-run wall-clock; EASE ran on two workers in parallel, rewiring on 2 processes).')


if __name__ == '__main__':
    main()
