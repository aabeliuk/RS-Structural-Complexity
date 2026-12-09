"""One-time check (EXP2/EXP3, 2026-12-09): EASE on GPU vs CPU on one instance, same code and settings.
Usage: RS_GPU_ID=0 python exp_ease_gpu_check.py <dataset> <exp2 condition>"""
import json, sys, time, numpy as np
import ease_gpu  # patch active when RS_EASE_GPU=1
import exp1_rerun as E, run_experiments as rx, exp2_train as T, torch
ds, cond = sys.argv[1], sys.argv[2]
tr, sp, base, info = T.condition(ds, cond)
main = json.load(open(f'results/exp1_study/runs/{ds}__b400k_s0__EASE.json'))
rx.EASE_REG_WEIGHTS = [int(main['ease_reg_weight'])]
rx.CONFIG['epochs'] = E.MAX_EPOCHS
print('cuda available:', torch.cuda.is_available())
t0 = time.time()
r = rx.run_single_experiment(tr, sp['test'], 'EASE', 'full', 100, len(tr), catalog_df=base, valid_df=sp['valid'])
print('seconds', round(time.time() - t0)); cpu = json.load(open(f'results/exp2/runs/{ds}__{cond}__EASE.json'))
keys = [k for k in cpu if (k.startswith('test_') or k.startswith('valid_')) and '@' in k and k in r]
d = {k: abs(float(r[k]) - float(cpu[k])) for k in keys}
print(f'{len(keys)} metrics compared; max |GPU - CPU| = {max(d.values()):.2e} ({max(d, key=d.get)}); within 1e-3: {max(d.values()) <= 1e-3}')
print('test ndcg@10 GPU', r['test_ndcg@10'], 'CPU', cpu['test_ndcg@10'], '| eval check max diff GPU', r.get('eval_check_max_diff'))
json.dump(dict(dataset=ds, condition=cond, n_metrics=len(keys), max_abs_diff=max(d.values()), diffs=d), open('results/exp2/ease_gpu_check_' + __import__('os').environ.get('RS_EASE_GPU', '0') + '.json', 'w'), indent=1)
