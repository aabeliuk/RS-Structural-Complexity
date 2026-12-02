"""
Experiment 2 with stronger data-selection baselines.

Runs the baselines in selection_baselines.py through the same pipeline as
run_experiments.py (same train/test split, same per-user budgets, same RecBole
training and evaluation), then compares them with the SC-guided strategies.

Baselines: popularity_head, popularity_tail, degree, item_similarity, svd_residual,
loss_pruning.
tce_selection is the selection-time form of truncated loss (T-CE, Wang et al. 2021):
the paper's pointwise CE loss, applied once before training. loss_pruning is the
same idea with a BPR loss.

External baselines (--external NAME): per-interaction scores computed by another
method's own code, read from cache/external_scores/<NAME>_<dataset>.csv with
columns user_id, item_id, score (higher = kept first). Used for SVV (Zhang et al.,
KDD 2025): --external svv. Datasets without a score file skip that baseline.
Core strategies (already in run_experiments.py): difficult_inverse (= SC-Low),
difficult (= SC-High), random, temporal.

run_experiments.py is imported, not modified. Existing files in results/ are never
overwritten: everything from this script goes to results/baselines/ and plots/.

Stored core results: the files results/<dataset>_<algorithm>.csv written before
2026-11-30 used SC rankings computed with accumulating shuffles (a bug fixed in
compute_difficult_ratings; cache version bumped from v3 to v4). They are stale and
are ignored by default. Run with --include-core so that SC-Low, SC-High, Random and
Temporal are regenerated with the fixed rankings, on the same split as the baselines.
--use-stored-core brings the old files back into the comparison, for diagnosis only.

Split consistency: if cache/difficult_ratings_<dataset>_v6_per_user_temporal.pkl
exists, its train/test split and SC rankings are reused. Otherwise the dataset is
loaded and preprocessed as in run_experiments.main() and the cache is written.

Usage:
    python run_baselines.py --include-core                # all nine strategies, all datasets and algorithms
    python run_baselines.py --include-core --datasets ml-1m --algorithms BPR --rates 10 50 100
    python run_baselines.py                               # baselines only
    python run_baselines.py --external svv --baselines    # add SVV only, to runs already stored
    python run_baselines.py --analyze-only                # tables and figure from stored CSVs

Outputs:
    results/baselines/runs/<dataset>_<algorithm>.csv      raw results. Resumable per strategy and rate:
                                                          only missing combinations are trained
                                                          (--force redoes everything)
    results/baselines/all_strategies_rpa.csv              every strategy, RPA vs 100% of the data
    results/baselines/summary_by_rate.csv                 median RPA per strategy and rate, bootstrap CI
    results/baselines/sc_low_vs_baselines.csv             paired comparison of SC-Low with each strategy
    results/baselines/reference_check.csv                 100%-data result here vs in the stored core runs
    results/baselines/baselines_table.tex
    plots/baselines_rpa.{pdf,png}
"""

import argparse
import glob
import inspect
import os
import pickle

import numpy as np
import pandas as pd

import selection_baselines as sb

OUT_DIR = 'results/baselines/'
RUNS_DIR = OUT_DIR + 'runs/'          # raw per-run files, kept apart from the summaries
CORE = ['difficult_inverse', 'difficult', 'random', 'temporal']
# Extra sampling seeds of the Random strategy (noise floor): name -> numpy seed.
# 'random' itself is drawn with CONFIG['random_seed'].
RANDOM_REPEATS = {'random_s43': 43, 'random_s44': 44}
SAMPLING_ONLY_CORE = CORE + list(RANDOM_REPEATS)
SC_LOW = 'difficult_inverse'
LABELS = {
    'difficult_inverse': 'SC-Low (ours)', 'difficult': 'SC-High', 'random': 'Random',
    'temporal': 'Temporal', 'popularity_head': 'Popularity (head)',
    'popularity_tail': 'Popularity (tail)', 'degree': 'Degree core',
    'item_similarity': 'Item similarity (Sim)',
    'svd_residual': 'SVD residual', 'loss_pruning': 'Loss pruning (BPR loss)',
    'tce_selection': 'T-CE loss (selection)',
    'svv': 'SVV (Shapley)',
    'tce_official': 'T-CE loss, authors\' code (selection)',
}
EXTERNAL_DIR = 'external_scores'
METRICS = ['precision', 'ndcg', 'mrr', 'recall']
N_BOOT = 5000


# =============================================================================
# RUN
# =============================================================================

def load_split(rx, dataset_name):
    """Train/test split and SC rankings for a dataset, reusing the cache when present."""
    cfg = rx.CONFIG
    cache_file = rx.difficult_cache_path(dataset_name)
    if os.path.exists(cache_file):
        print(f"  Reusing cached split and SC rankings: {cache_file}")
        return rx.compute_difficult_ratings(None, dataset_name), 'cache'
    print(f"  No cache for {dataset_name}: loading and preprocessing as in run_experiments.main()")
    df = rx.load_inter_file(dataset_name)
    kwargs = dict(target_interactions=cfg['target_interactions'], min_r=cfg['min_ratings'],
                  min_total_ratings=cfg['min_total_ratings_per_user'])
    if 'min_items' in inspect.signature(rx.preprocess_data_balanced).parameters and 'min_items' in cfg:
        kwargs['min_items'] = cfg['min_items']
    df = rx.preprocess_data_balanced(df, **kwargs)
    return rx.compute_difficult_ratings(df, dataset_name), 'recomputed'


def baseline_scores(rx, dataset_name, train_df, baselines, force):
    path = os.path.join(rx.CONFIG['cache_dir'], f'baseline_scores_{dataset_name}.pkl')
    scores = {}
    if os.path.exists(path) and not force:
        with open(path, 'rb') as f:
            scores = pickle.load(f)
        if any(not s.index.equals(train_df.index) for s in scores.values()):
            scores = {}                                   # split changed: recompute
    missing = [b for b in baselines if b not in scores]
    if missing:
        print(f"  Computing baseline scores: {missing}")
        scores.update(sb.compute_baseline_scores(
            train_df, n_components=rx.CONFIG['n_components'],
            seed=rx.CONFIG['random_seed'], baselines=missing))
        with open(path, 'wb') as f:
            pickle.dump(scores, f)
    return scores


def external_scores(rx, dataset_name, train_df, names):
    """Scores of external methods for this dataset; methods without a file are left out."""
    out = {}
    for name in names:
        path = os.path.join(rx.CONFIG['cache_dir'], EXTERNAL_DIR, f'{name}_{dataset_name}.csv')
        if os.path.exists(path):
            out[name] = sb.load_external_scores(train_df, path)
        else:
            print(f"  no external scores for '{name}' on {dataset_name} ({path}): skipped")
    return out


def run(args):
    import run_experiments as rx
    from recbole.utils import init_seed
    cfg = rx.CONFIG
    rx.setup_directories()
    os.makedirs(RUNS_DIR, exist_ok=True)
    datasets = args.datasets or cfg['datasets']
    algorithms = args.algorithms or cfg['algorithms']
    rates = args.rates or cfg['sampling_rates']
    wanted = list(args.baselines) + list(args.external) + (CORE if args.include_core else [])
    if args.include_core and args.random_repeats:
        wanted += list(RANDOM_REPEATS)

    for dataset_name in datasets:
        print('=' * 80 + f"\nDataset: {dataset_name}\n" + '=' * 80)
        np.random.seed(cfg['random_seed'])
        init_seed(cfg['random_seed'], True)
        data = scores = None

        for algorithm in algorithms:
            # 'BPR@43' = BPR trained with RecBole seed 43 (noise floor of training)
            model_name, _, seed_txt = algorithm.partition('@')
            train_seed = int(seed_txt) if seed_txt else None
            path = os.path.join(RUNS_DIR, f'{dataset_name}_{algorithm}.csv')
            old = pd.read_csv(path) if os.path.exists(path) and not args.force else pd.DataFrame()
            if len(old) and 'status' in old.columns:          # failed runs are retried, not kept
                old = old[old['status'] == 'success']
            done = set(zip(old['strategy'], old['sampling_rate'])) if len(old) else set()
            skip = set()
            if rx.holdout_mode(dataset_name) == 'random':
                skip = {'temporal'}          # no timestamps: no temporal order to sample by
            wanted_here = [s for s in wanted if s not in skip]
            if all((s, r) in done for s in wanted_here for r in rates):
                print(f"  {algorithm}: nothing to do")
                continue

            if data is None:                                # load the dataset only when needed
                try:
                    data, split_source = load_split(rx, dataset_name)
                except FileNotFoundError as e:
                    print(f"  skipping: {e}")
                    break
                train_df, test_df = data['global_train_df'], data['global_test_df']
                valid_df = data['global_valid_df']
                per_user = data['per_user_difficulty']
                hold = data['holdout_mode']
                scores = baseline_scores(rx, dataset_name, train_df, args.baselines, args.force)
                scores.update(external_scores(rx, dataset_name, train_df, args.external))
            strategies = [s for s in wanted_here if s in SAMPLING_ONLY_CORE or s in scores]

            print(f"  Algorithm: {algorithm}")
            rows = []
            for rate in rates:
                todo = [s for s in strategies if (s, rate) not in done]
                if not todo:
                    continue
                if rate == 100:
                    # every strategy selects all the data: train once, record for all
                    prev = old[old['sampling_rate'] == 100] if len(old) else old
                    if len(prev):
                        res = prev.iloc[0].drop(['dataset', 'algorithm', 'split_source'], errors='ignore').to_dict()
                    else:
                        full = train_df.sample(frac=1, random_state=cfg['random_seed'])
                        res = rx.run_single_experiment(full, test_df, model_name, 'full', 100, len(full),
                                                       catalog_df=train_df, valid_df=valid_df,
                                                       seed=train_seed)
                        print(f"    100%  all data  P@{cfg['eval_k']}={res['precision']:.4f}")
                    rows += [dict(res, strategy=s) for s in todo]
                    continue
                for s in todo:
                    if s in SAMPLING_ONLY_CORE:
                        # seed the global numpy state so that every sample is reproducible
                        np.random.seed(RANDOM_REPEATS.get(s, cfg['random_seed']))
                        sample = rx.stratified_per_user_sample(
                            train_df, per_user, rate, strategy='random' if s in RANDOM_REPEATS else s)
                    else:
                        sample = sb.sample(train_df, scores, s, rate, seed=cfg['random_seed'])
                    res = rx.run_single_experiment(sample, test_df, model_name, s, rate, len(sample),
                                                   catalog_df=train_df, valid_df=valid_df,
                                                   seed=train_seed)
                    print(f"    {rate:3d}%  {s:18s} n={len(sample):7,d}  P@{cfg['eval_k']}={res['precision']:.4f}")
                    rows.append(res)
            new = pd.DataFrame(rows)
            if len(new):
                new['dataset'], new['algorithm'], new['split_source'] = dataset_name, algorithm, split_source
                new['holdout_mode'] = hold
            pd.concat([old, new], ignore_index=True).to_csv(path, index=False)
            print(f"    saved {path} (+{len(new)} rows)")


# =============================================================================
# ANALYSIS
# =============================================================================

def load_results(results_dir, use_stored_core=False):
    """Results of this script, plus the stored core results only when asked for."""
    frames = []
    for path in (glob.glob(os.path.join(results_dir, '*.csv')) if use_stored_core else []):
        try:
            d = pd.read_csv(path)
        except Exception:
            continue
        if {'strategy', 'sampling_rate', 'dataset', 'algorithm'} <= set(d.columns):
            if set(d['strategy'].unique()) <= set(CORE):      # per-run files only, not summaries
                frames.append(d.assign(source='core'))
    for path in glob.glob(os.path.join(RUNS_DIR, '*.csv')):
        d = pd.read_csv(path)
        if {'strategy', 'sampling_rate', 'dataset', 'algorithm', 'split_source'} <= set(d.columns):
            frames.append(d.assign(source='baselines'))
    if not frames:
        raise SystemExit('No result files found.')
    d = pd.concat(frames, ignore_index=True)
    if 'status' in d.columns:
        d = d[d['status'].fillna('success') == 'success']
    # a strategy re-run here (--include-core) replaces the stored core result, except at
    # 100% of the data, where both are kept so the two runs can be compared
    dup = d.sort_values('source').duplicated(['dataset', 'algorithm', 'strategy', 'sampling_rate'], keep='first')
    d = d.sort_values('source')[~(dup & (d.sort_values('source').sampling_rate < 100)).values]
    return d


def add_rpa(d, metrics):
    """RPA = 100 * (metric - metric at 100% of the data) / metric at 100%, per source."""
    key = ['dataset', 'algorithm', 'source']
    ref = (d[d.sampling_rate == 100].groupby(key)[metrics].mean()
           .rename(columns={m: f'{m}_full' for m in metrics}).reset_index())
    d = d.merge(ref, on=key, how='left')
    for m in metrics:
        full = d[f'{m}_full'].where(d[f'{m}_full'] > 0)
        d[f'{m}_rpa'] = 100 * (d[m] - full) / full
    return d


def boot_ci_median(values, groups, rng):
    """95% CI of the median, resampling datasets (all their algorithm rows kept)."""
    codes, uniq = pd.factorize(groups)
    members = [values[codes == g] for g in range(len(uniq))]
    if len(uniq) < 2:
        return np.nan, np.nan
    draws = [np.nanmedian(np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))]))
             for _ in range(N_BOOT)]
    return tuple(np.nanpercentile(draws, [2.5, 97.5]))


def analyze(results_dir='results/', plots_dir='plots/', use_stored_core=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    d = load_results(results_dir, use_stored_core)
    metrics = [m for m in METRICS if m in d.columns and d[m].notna().any()]
    d = add_rpa(d, metrics)
    rng = np.random.default_rng(42)
    d.to_csv(os.path.join(OUT_DIR, 'all_strategies_rpa.csv'), index=False)

    # ---- do the 100% runs here agree with the stored core runs?
    full = d[d.sampling_rate == 100].groupby(['dataset', 'algorithm', 'source'])[metrics].mean().unstack('source')
    if {'core', 'baselines'} <= set(full.columns.get_level_values(1)):
        chk = pd.DataFrame({f'{m}_ratio_baselines_over_core': full[(m, 'baselines')] / full[(m, 'core')]
                            for m in metrics}).dropna(how='all').reset_index()
        chk.to_csv(os.path.join(OUT_DIR, 'reference_check.csv'), index=False)
        col = f'{metrics[0]}_ratio_baselines_over_core'
        if len(chk):
          print(f"Reference check ({metrics[0]} at 100%, this run / stored core run): "
              f"median {chk[col].median():.3f}, range {chk[col].min():.3f} to {chk[col].max():.3f} "
              f"over {len(chk)} dataset-algorithm pairs. Values far from 1 mean the splits differ.")

    sub = d[d.sampling_rate < 100]
    # ---- median RPA per strategy and rate
    rows = []
    for m in metrics:
        for (s, r), g in sub.groupby(['strategy', 'sampling_rate']):
            v = g[f'{m}_rpa'].to_numpy(float)
            lo, hi = boot_ci_median(v, g['dataset'].to_numpy(), rng)
            rows.append({'metric': m, 'strategy': s, 'sampling_rate': r, 'median_rpa': np.nanmedian(v),
                         'ci_low': lo, 'ci_high': hi, 'n_pairs': int(np.isfinite(v).sum()),
                         'n_datasets': g['dataset'].nunique()})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUT_DIR, 'summary_by_rate.csv'), index=False)

    # ---- SC-Low against every other strategy, paired by dataset x algorithm x rate
    rows = []
    for m in metrics:
        wide = sub.pivot_table(index=['dataset', 'algorithm', 'sampling_rate'], columns='strategy',
                               values=f'{m}_rpa')
        if SC_LOW not in wide.columns:
            continue
        for s in [c for c in wide.columns if c != SC_LOW]:
            for scope, w in [('all rates', wide)] + [(f'{r}%', wide.xs(r, level='sampling_rate', drop_level=False))
                                                     for r in sorted(sub.sampling_rate.unique())]:
                pair = w[[SC_LOW, s]].dropna()
                if len(pair) == 0:
                    continue
                diff = (pair[SC_LOW] - pair[s]).to_numpy()
                lo, hi = boot_ci_median(diff, pair.index.get_level_values('dataset').to_numpy(), rng)
                rows.append({'metric': m, 'versus': s, 'scope': scope, 'median_diff_rpa': np.median(diff),
                             'ci_low': lo, 'ci_high': hi, 'sc_low_win_rate': float((diff > 0).mean()),
                             'n_pairs': len(pair),
                             'n_datasets': pair.index.get_level_values('dataset').nunique()})
    versus = pd.DataFrame(rows)
    versus.to_csv(os.path.join(OUT_DIR, 'sc_low_vs_baselines.csv'), index=False)

    main_metric = 'ndcg' if 'ndcg' in metrics else metrics[0]
    write_table(summary, versus, main_metric)
    plot(summary, main_metric, plots_dir)

    pd.set_option('display.width', 200)
    print(f"\nMedian RPA ({main_metric}) by strategy and sampling rate:")
    print(summary[summary.metric == main_metric].pivot(index='strategy', columns='sampling_rate',
                                                       values='median_rpa').round(1).to_string())
    if len(versus):
        print(f"\nSC-Low minus each strategy ({main_metric} RPA, all rates; positive = SC-Low better):")
        v = versus[(versus.metric == main_metric) & (versus.scope == 'all rates')]
        print(v[['versus', 'median_diff_rpa', 'ci_low', 'ci_high', 'sc_low_win_rate', 'n_pairs',
                 'n_datasets']].round(2).to_string(index=False))


def write_table(summary, versus, metric):
    s = summary[summary.metric == metric]
    rates = [r for r in (10, 30, 50) if r in set(s.sampling_rate)] or sorted(s.sampling_rate.unique())[:3]
    order = [k for k in LABELS if k in set(s.strategy)]
    lines = ['% Generated by run_baselines.py -- do not edit by hand',
             r'\begin{tabular}{l' + 'r' * len(rates) + 'rr}', r'\toprule',
             r' & \multicolumn{' + str(len(rates)) + r'}{c}{Median RPA (\%) at sampling rate} & '
             r'\multicolumn{2}{c}{SC-Low vs.\ strategy} \\',
             'Strategy & ' + ' & '.join(f'{r}\\%' for r in rates) + r' & $\Delta$RPA [95\% CI] & Win rate \\',
             r'\midrule']
    for k in order:
        cells = []
        for r in rates:
            x = s[(s.strategy == k) & (s.sampling_rate == r)]
            cells.append(f"{x.median_rpa.iloc[0]:.1f}" if len(x) else '--')
        v = versus[(versus.metric == metric) & (versus.versus == k) & (versus.scope == 'all rates')] \
            if len(versus) else versus
        if len(v):
            v = v.iloc[0]
            tail = f"{v.median_diff_rpa:+.1f} [{v.ci_low:+.1f}, {v.ci_high:+.1f}] & {100 * v.sc_low_win_rate:.0f}\\%"
        else:
            tail = '-- & --'
        lines.append(f"{LABELS[k]} & " + ' & '.join(cells) + f" & {tail} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    with open(os.path.join(OUT_DIR, 'baselines_table.tex'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def plot(summary, metric, plots_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 7.5, 'xtick.labelsize': 8,
        'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True,
        'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.dpi': 300,
    })
    # fixed colour, marker and line style per strategy (identity never by colour alone)
    style = {
        'difficult_inverse': ('#257de0', 'o', '-', 2.4),
        'random': ('#6b6b6b', 's', '--', 1.4),
        'temporal': ('#f47230', '^', '-', 1.4),
        'popularity_head': ('#00b894', 'v', '-', 1.4),
        'degree': ('#f2a600', 'D', '-', 1.4),
        'svd_residual': ('#6a4ce2', 'P', '-', 1.4),
        'tce_selection': ('#ec4647', 'X', '-', 1.4),
        'loss_pruning': ('#ec4647', 'x', ':', 1.0),
        'svv': ('#191919', '*', '-', 1.4),
        'tce_official': ('#ec4647', 'X', '-', 1.6),
        'item_similarity': ('#8a8a8a', 'h', '-.', 1.2),
        'difficult': ('#ee7fac', '<', ':', 1.2),
        'popularity_tail': ('#008a17', '>', ':', 1.2),
    }
    s = summary[summary.metric == metric]
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    for k, (color, marker, ls, lw) in style.items():
        g = s[s.strategy == k].sort_values('sampling_rate')
        if not len(g):
            continue
        ax.plot(g.sampling_rate, g.median_rpa, color=color, marker=marker, ls=ls, lw=lw, ms=4.5,
                label=LABELS[k], zorder=3 if k == SC_LOW else 2)
        if k == SC_LOW:
            ax.fill_between(g.sampling_rate, g.ci_low, g.ci_high, color=color, alpha=0.15, lw=0)
    ax.axhline(0, color='#333333', lw=0.8)
    ax.set_xlabel('Sampling rate (% of each user\'s interactions)')
    ax.set_ylabel(f'Median RPA, {metric.upper()}@10 (%)')
    ax.legend(frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5))
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(plots_dir, f'baselines_rpa.{ext}'))
    plt.close(fig)
    print(f"wrote {plots_dir}baselines_rpa.pdf/.png and tables in {OUT_DIR}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets', nargs='*', default=None)
    ap.add_argument('--algorithms', nargs='*', default=None)
    ap.add_argument('--rates', nargs='*', type=int, default=None)
    ap.add_argument('--baselines', nargs='*', default=sb.ALL_BASELINES, choices=sb.ALL_BASELINES)
    ap.add_argument('--external', nargs='*', default=[],
                    help='external score baselines, read from cache/external_scores/<NAME>_<dataset>.csv')
    ap.add_argument('--include-core', action='store_true', help='also re-run the four core strategies')
    ap.add_argument('--random-repeats', action='store_true',
                    help='with --include-core: also the Random strategy with sampling seeds 43 and 44')
    ap.add_argument('--force', action='store_true', help='redo runs and scores that already exist')
    ap.add_argument('--analyze-only', action='store_true')
    ap.add_argument('--use-stored-core', action='store_true',
                    help='include the stale results/<dataset>_<algorithm>.csv files in the analysis')
    args = ap.parse_args()
    if not args.analyze_only:
        run(args)
    analyze(use_stored_core=args.use_stored_core)


if __name__ == '__main__':
    main()
