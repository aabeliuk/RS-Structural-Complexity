"""
Readout study, Phase 2 (EXP4_DESIGN.md amendment of 2026-12-11, f1a1c26): the chosen variant on the 10 added
datasets, same code as Phase 1 (exp4_readouts.run_dataset, relocation on). Variant: log(R1mic corrected /
R1mic popularity), mean over 10 draws. One-sided Spearman with the stored primary target.
  nice -n 19 python exp4_readouts_phase2.py run [procs]   |   python exp4_readouts_phase2.py report
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import exp4_readouts as R
import exp1_study_analysis as A

ADDED = ['gowalla', 'foursquare_TKY', 'tmall-buy', 'retailrocket-view', 'ta-feng', 'mind', 'Amazon_Electronics',
         'KGRec-music', 'Amazon_Clothing_Shoes_and_Jewelry', 'Alibaba-iFashion']
OUT = 'results/exp4/readouts_phase2/'
R.MAIN = ADDED                                   # the guard now admits exactly the 10 added datasets


def job(ds):
    p = OUT + f'{ds}.json'
    if os.path.exists(p):
        return
    t0 = time.time()
    r = dict(dataset=ds, reloc_on=R.run_dataset(ds, True), seconds=time.time() - t0)
    json.dump(r, open(p, 'w'), indent=1)
    print(ds, f"{r['seconds']:.0f}s", flush=True)


def report():
    fu = pd.read_csv(A.OUT + 'dataset_table_followup.csv', index_col=0)
    J = {d: json.load(open(OUT + f'{d}.json'))['reloc_on']['draws'] for d in ADDED}
    v = lambda d, s: np.mean([np.log(x[s]['R1mic'] / x['pop']['R1mic']) for x in J[d]])
    X = fu.loc[ADDED, [A.PRIMARY]].copy()
    X['variant_corrected'] = [v(d, 'corrected') for d in ADDED]
    X['variant_correction_off'] = [v(d, 'plain') for d in ADDED]
    X['draw_sd_corrected'] = [np.std([np.log(x['corrected']['R1mic'] / x['pop']['R1mic']) for x in J[d]], ddof=1) for d in ADDED]
    X['stored_C6_gain'] = pd.read_csv('results/exp4/phase2_values.csv', index_col=0)['H10a'].loc[ADDED]
    print('READOUT STUDY, PHASE 2 (confirmatory for the named variant), 10 added datasets\n')
    print(X.round(4).to_markdown())
    rows = []
    for c, lab in [('variant_corrected', 'R1mic, relocation on, corrected, log ratio [TEST]'),
                   ('variant_correction_off', 'same, correction off'), ('stored_C6_gain', 'stored C6-gain (H10a)')]:
        r, _ = A.corr(X, c, A.PRIMARY)
        p1 = spearmanr(X[c], X[A.PRIMARY], alternative='greater').pvalue
        rows.append(dict(score=lab, rho=r['rho'], ci_lo=r['lo'], ci_hi=r['hi'], p_one_sided=p1))
    print('\n' + pd.DataFrame(rows).to_markdown(index=False, floatfmt='.4f'))
    X.to_csv('results/exp4/readouts_phase2_values.csv')


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        os.makedirs(OUT, exist_ok=True)
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as p:
            p.map(job, ADDED, chunksize=1)
    else:
        report()
