# Handoff: Experiment 2 baselines

Instructions for the Claude Code session on the server. Written on 2026-11-30 from
a session that has no RecBole and no datasets, so `run_baselines.py` was tested
only against a stub of `run_experiments.py`. Expect to fix small integration
problems in `run_baselines.py`; report every change you make.

## Why

Reviewers at KDD 2026 and ICDM 2026 said the data-selection experiment
(Experiment 2: SC-Low vs SC-High, Random, Temporal) has weak baselines and asked
for popularity-based, degree-based, loss-based pruning and denoising baselines.

## Bug fix that invalidates the stored Experiment 2 results

`compute_difficult_ratings` in `run_experiments.py` never reset `df_random` between
the 10 partitions, so the shuffles accumulated (partition j was scored against a
matrix with partitions 1..j shuffled). This is fixed: each partition now starts
from the unperturbed training data. The same function now also applies structural
relocation (`CONFIG['alpha']`, forced to 0 on implicit data). The cache name was bumped from `_v3_` to
`_v4_`, so SC rankings are recomputed and old caches are ignored.

Consequence: every stored `results/<dataset>_<algorithm>.csv` and the old RPA plots
were produced with the buggy rankings and are stale. Experiment 2 is regenerated
in full by this run (`--include-core`). Leave the old files in place.

## What was added

- `selection_baselines.py`: scores and samplers for five baselines. Pure
  numpy/pandas/scipy.
  - `popularity_head`, `popularity_tail`: per user, most / least popular items.
  - `degree`: global selection by user-degree x item-degree, at least one
    interaction per user, same total as the per-user strategies.
  - `svd_residual`: per user, lowest squared error of a plain rank-k SVD of the
    training matrix (no perturbation).
  - `loss_pruning`: per user, lowest BPR loss under a numpy BPR-MF scorer
    trained on the full training set. This is the selection-time form of truncated
    loss (T-CE; Wang et al., "Denoising implicit feedback for recommendation",
    WSDM 2021, code at github.com/WenjieWWJ/DenoisingRec).
  - External scores: `run_baselines.py --external NAME` reads
    `cache/external_scores/<NAME>_<dataset>.csv` (columns `user_id, item_id, score`,
    higher = kept first) and uses them per user like the other baselines. This is
    how SVV is added (see "SVV baseline" below).
- `run_baselines.py`: imports `run_experiments.py` (does not modify it), reuses
  its split, per-user budgets, training and evaluation, runs the baselines, and
  writes comparison tables and a figure. Read its module docstring first.

Strategy names in the code: `difficult_inverse` = SC-Low (ours), `difficult` = SC-High.

## Rules

- Do not modify `run_experiments.py` or `structural_perturbation.py` beyond the
  fix already committed.
- Do not overwrite or delete anything in `results/`, `plots/` or `cache/`. All new
  outputs go to `results/baselines/`, `plots/baselines_rpa.*` and
  `cache/baseline_scores_*.pkl`.
- Do not edit any `.tex` file.

## Steps

1. `git pull --rebase origin main`, activate the RS venv. Confirm with
   `git log -3` and `grep -n "v4_per_user_temporal" run_experiments.py` that the
   fix is present.
2. Inventory, before running anything: which datasets in `CONFIG['datasets']` have
   an `.inter` file, and which stored core results exist with their dates.
3. Smoke test on one small dataset:
   `python run_baselines.py --include-core --datasets <name> --algorithms BPR --rates 10 100`
   Fix integration errors.
4. Full run in tmux or with nohup, logging to `results/baselines/run.log`:
   `python run_baselines.py --include-core`
   This runs nine strategies (four core, five baselines) at nine rates plus one
   full-data run per dataset and algorithm: 82 trainings per pair, about twice the
   original Experiment 2. It is resumable (finished dataset-algorithm files are
   skipped). Keep polling until done.
5. `python run_baselines.py --analyze-only` rebuilds tables and the figure.
   For diagnosis only, `--analyze-only --use-stored-core` adds the stale stored
   results; use it once to report how much SC-Low changed with the fix.
6. Write `BASELINES_RESULTS.md` in the repo root with:
   - the inventory from step 2 and the datasets/algorithms run, skipped or failed;
   - the preprocessing used (state whether `min_items=500` was active) and, per
     dataset, users, items and training interactions;
   - the two tables the script prints (median RPA by strategy and rate; SC-Low
     minus each strategy with CI and win rate), for NDCG and for the other metrics
     from `results/baselines/sc_low_vs_baselines.csv`;
   - the same SC-Low vs baseline comparison split by algorithm;
   - old vs new: median RPA of SC-Low, SC-High, Random and Temporal per rate in the
     stale stored results and in this run, side by side;
   - for each dataset, whether it is implicit (all ratings equal) and the Spearman
     correlation between the SC score and the `svd_residual` score over training
     interactions (see "Things to check" below);
   - every change made to the scripts. Numbers only; no interpretation.
7. Commit and push. `results/`, `plots/` and `cache/` are ignored, so force-add
   only this experiment's outputs (not the cache):

   ```
   git add BASELINES_RESULTS.md run_baselines.py selection_baselines.py svv_scores.py
   git add -f results/baselines plots/baselines_rpa.pdf plots/baselines_rpa.png
   git commit -m "Experiment 2 with baselines: results"
   git push origin main
   ```

## SVV baseline (after the main run has started)

SVV = "Shapley Value-driven Data Pruning for Recommender Systems" (Zhang, Zhang,
Cui, Ma; KDD 2025; arXiv 2505.22057). It assigns each user-item interaction a
Shapley value from a trained model and prunes the low-valued ones. It is the
closest published method to SC-guided selection, and it is model-dependent. The
authors' code is at https://doi.org/10.5281/zenodo.15487805. Nobody on our side
has opened that code yet, so start with an assessment.

A. Assess (report before spending compute):
   - download and read the code and README; list dependencies and whether they
     install in a separate venv (do not change the RS venv);
   - what input format it needs, which base model it trains, whether it handles
     explicit ratings or implicit feedback only;
   - whether it outputs a value per training interaction, or how to obtain one;
   - time and memory for one of our 100k-interaction datasets.
   Write this as a short section in `BASELINES_RESULTS.md` and stop for
   confirmation if it needs more than about one GPU-hour per dataset or changes
   to their method.
B. Produce scores. For each dataset, export the training split actually used
   (`global_train_df` from `cache/difficult_ratings_<dataset>_v4_per_user_temporal.pkl`;
   never the test interactions), run the authors' code with their default
   hyperparameters, and write `cache/external_scores/svv_<dataset>.csv` with
   columns `user_id, item_id, score`, using the original ids and score = Shapley
   value (higher = more valuable = kept first). Keep a script
   `svv_scores.py` in the repo that does this, so it is reproducible. Record any
   deviation from their defaults.
C. Run it through the same pipeline; only the missing strategy is trained:
   `python run_baselines.py --external svv --baselines`
   `run_baselines.py` prints the share of training interactions matched to a
   score; it should be close to 100%. Datasets without a score file are skipped.
D. In `BASELINES_RESULTS.md`, report SVV in the same tables as the other
   strategies, the datasets it covers, and its scoring time per dataset next to
   the time of the SC score.

Not planned as baselines (reweighting inside a specific model, no subset
produced): BOD, AutoDenoise, RGCF.

## Denoisers as full-data competitors (second comparison)

The baselines above use each method as a *selection rule*: its per-interaction
score picks a fixed share of the data before training. Published denoisers are
normally used differently: they see all the data and drop or down-weight
interactions while training. The authors want both comparisons. Nothing for this
part is implemented yet; implement it on the server, where RecBole is available,
in a new script `run_denoising_competitors.py` that imports `run_experiments.py`
and `run_baselines.py` and does not modify them.

Question to answer: does SC-Low on a subset match or beat a denoiser that trains
on all the data?

Methods:
1. T-CE (Wang et al., WSDM 2021; code github.com/WenjieWWJ/DenoisingRec). In each
   training step the per-sample losses are computed and the largest ones are
   dropped; the drop rate grows linearly from 0 to a maximum over the first
   iterations. Use the authors' defaults for the maximum drop rate and the ramp
   length (read them from their run script and logs; record the values).
   Implement it inside RecBole so that training, negative sampling and evaluation
   stay identical to our pipeline: subclass the RecBole model and override the
   loss to work per sample. Do NeuMF (pointwise cross-entropy, as in the original)
   and BPR (same truncation applied to the pairwise loss; call it T-BPR and state
   that it is our adaptation). Other algorithms only if the change is equally small.
2. SVV at its own operating point: prune with the authors' recommended pruning
   ratio (from their paper/code) using the Shapley values from the SVV section,
   then train with our pipeline. If the ratio is tuned per dataset in their code,
   use their procedure on our validation data only, never the test set.

Runs, per dataset and algorithm, same split and test set as `run_baselines.py`:
   a. normal training on 100% of the data (already produced: the `full` run);
   b. T-CE on 100% of the data;
   c. SVV at its own pruning ratio;
   d. SC-Low at each sampling rate (already produced);
   e. T-CE trained on the SC-Low subset at 30% and 50% (do the two combine?).

Report in `BASELINES_RESULTS.md`, with outputs under
`results/baselines/competitors/`:
   - RPA versus (a) for b, c and for d at 10/30/50%, median over datasets with a
     bootstrap CI over datasets, per algorithm and pooled;
   - win rate of SC-Low at each rate against b and against c;
   - the SC-Low rate needed to match b (smallest rate whose median RPA is not
     below T-CE's), per algorithm;
   - training time of each option;
   - the hyperparameters used for T-CE and SVV, and a sanity check that T-CE
     reproduces a gain over normal training on at least one dataset from its
     paper (or state that it does not on our data).
Before the full run, test on one dataset and report the design back if anything
in this section cannot be done as written.

## Things to check and report (do not fix)

Reading `compute_difficult_ratings` in `run_experiments.py`:

1. `compute_difficult_ratings` now perturbs each partition as the paper describes:
   a share `CONFIG['alpha']` (0.7) of the partition has its values shuffled and the
   rest is relocated to empty cells; on binary/implicit data alpha is forced to 0
   (relocation only). Before this change the function shuffled values only, which
   did nothing on implicit data. Report, per dataset, whether it is implicit and
   the alpha actually used (the function prints it), and the Spearman correlation
   asked in step 6.
2. `analytical_structural_perturbation_v2` in `structural_perturbation.py` has the
   same pattern across `n_iterations` (its `df_random` is created before the loop).
   It only matters when `n_iterations > 1`. Report which value the Experiment 1
   metrics were computed with, if you can tell.
