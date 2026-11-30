# Handoff: Experiment 2 baselines

Instructions for the Claude Code session on the server. Written on 2026-11-30 from
a session that has no RecBole and no datasets, so `run_baselines.py` was tested
only against a stub of `run_experiments.py`. Expect to fix small integration
problems in `run_baselines.py`; report every change you make.

## Why

Reviewers at KDD 2026 and ICDM 2026 said the data-selection experiment
(Experiment 2: SC-Low vs SC-High, Random, Temporal) has weak baselines and asked
for popularity-based, degree-based, loss-based pruning and denoising baselines.

## What was added

- `selection_baselines.py`: scores and samplers for five baselines. Pure
  numpy/pandas/scipy.
  - `popularity_head`, `popularity_tail`: per user, most / least popular items.
  - `degree`: global selection by user-degree x item-degree, at least one
    interaction per user, same total as the per-user strategies.
  - `svd_residual`: per user, lowest squared error of a plain rank-k SVD of the
    training matrix (no perturbation).
  - `loss_pruning`: per user, lowest BPR loss under a numpy BPR-MF scorer
    trained on the full training set (model-dependent denoising baseline).
- `run_baselines.py`: imports `run_experiments.py` (does not modify it), reuses
  its split, per-user budgets, training and evaluation, runs the baselines, and
  writes comparison tables and a figure. Read its module docstring first.

Strategy names in the code: `difficult_inverse` = SC-Low (ours), `difficult` = SC-High.

## Rules

- Do not modify `run_experiments.py` or `structural_perturbation.py`.
- Do not overwrite or delete anything in `results/`, `plots/` or `cache/`. All new
  outputs go to `results/baselines/`, `plots/baselines_rpa.*` and
  `cache/baseline_scores_*.pkl`.
- Do not edit any `.tex` file.

## Steps

1. `git pull --rebase origin main`, activate the RS venv.
2. Inventory, before running anything:
   - which `cache/difficult_ratings_<dataset>_v3_per_user_temporal.pkl` files exist;
   - which stored core results `results/<dataset>_<algorithm>.csv` exist, their
     dates, and which strategies, rates and metric columns they contain.
   The cache holds the train/test split used for the stored core results. When it
   exists, `run_baselines.py` reuses it, so baselines and core results share data.
3. Smoke test on one small dataset that has a cache:
   `python run_baselines.py --datasets <name> --algorithms BPR --rates 10 100`
   Fix integration errors. Check the "Reference check" line it prints: the 100%
   result of this run divided by the stored core 100% result should be close to 1.
4. Full run in tmux or with nohup, logging to `results/baselines/run.log`:
   `python run_baselines.py`
   It is resumable (finished dataset-algorithm files are skipped). It adds
   5 baselines x 9 rates + 1 full-data run per dataset and algorithm, so expect a
   runtime comparable to the original Experiment 2 run. Keep polling until done.
5. For any dataset with no cache, or whose reference-check ratio is off by more
   than about 5%, the stored core results are not comparable. Re-run the core
   strategies for those datasets in the same pass:
   `python run_baselines.py --datasets <names> --include-core --force`
6. `python run_baselines.py --analyze-only` rebuilds tables and the figure.
7. Write `BASELINES_RESULTS.md` in the repo root with:
   - the inventory from step 2 and the datasets/algorithms run, skipped or failed;
   - the reference-check summary and the datasets handled under step 5;
   - the two tables the script prints (median RPA by strategy and rate; SC-Low
     minus each strategy with CI and win rate), for NDCG and for the other metrics
     from `results/baselines/sc_low_vs_baselines.csv`;
   - the same SC-Low vs baseline comparison split by algorithm;
   - for each dataset, whether it is implicit (all ratings equal) and the Spearman
     correlation between the SC-Low ranking score and the `svd_residual` score
     over training interactions (see "Things to check" below);
   - every change made to the scripts. Numbers only; no interpretation.
8. Commit and push. `results/`, `plots/` and `cache/` are ignored, so force-add
   only this experiment's outputs (not the cache):

   ```
   git add BASELINES_RESULTS.md run_baselines.py selection_baselines.py
   git add -f results/baselines plots/baselines_rpa.pdf plots/baselines_rpa.png
   git commit -m "Experiment 2 baselines: results"
   git push origin main
   ```

## Things to check and report (do not fix)

Reading `compute_difficult_ratings` in `run_experiments.py`:

1. The SC score used for selection permutes rating values only (10 partitions),
   with no structural relocation. On implicit datasets all ratings are equal, so
   the permutation changes nothing, M^P = M, and the score reduces to the squared
   error of a plain rank-k SVD of M. If so, SC-Low and `svd_residual` select
   (almost) the same interactions there. Report the correlation asked in step 7.
2. `df_random` is created once before the partition loop and never reset, so the
   permutations accumulate: partition j is scored against a matrix in which
   partitions 1..j are all shuffled. Confirm whether this is what the code does.
