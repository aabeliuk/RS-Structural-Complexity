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
  - `item_similarity`: per user, keep interactions whose item is most similar
    (mean cosine similarity) to the user's other items. This is the "Sim" pruning
    baseline of the SVV paper. Added 2026-12-01; because runs resume per strategy,
    `python run_baselines.py --include-core` trains only what is missing.
  - `degree`: global selection by user-degree x item-degree, at least one
    interaction per user, same total as the per-user strategies.
  - `svd_residual`: per user, lowest squared error of a plain rank-k SVD of the
    training matrix (no perturbation).
  - `tce_selection`: per user, lowest binary cross-entropy loss under a numpy MF
    scorer trained with the pointwise CE loss and sampled negatives that T-CE is
    defined on (factor size 32). This is the selection-time form of truncated loss
    (T-CE; Wang et al., WSDM 2021): the same criterion, applied once before
    training. Added 2026-12-01 after reading the paper; preferred over
    `loss_pruning`.
  - `loss_pruning`: the same idea with a BPR loss (kept for comparison).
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
   git add BASELINES_RESULTS.md run_baselines.py selection_baselines.py svv_scores.py .gitignore
   git add -f results/baselines plots/baselines_rpa.pdf plots/baselines_rpa.png
   git commit -m "Experiment 2 with baselines: results"
   git push origin main
   ```

## SVV baseline (after the main run has started)

SVV = "Shapley Value-driven Data Pruning for Recommender Systems" (Zhang, Zhang,
Cui, Ma; KDD 2025; arXiv 2505.22057). It assigns each user-item interaction a
Shapley value from a trained model and prunes the low-valued ones. It is the
closest published method to SC-guided selection, and it is model-dependent.

Code: https://github.com/Forrest-Stone/SVV, branch `code`, commit 43a55de
(also archived at https://doi.org/10.5281/zenodo.15487805). The repository has no
licence file: clone it into `external/SVV/` at run time, add `external/` to
`.gitignore`, and do not copy its source files into this repo.

What the code does (from reading it on 2026-11-30; it has not been run by us):
- One example only, Amazon "CDs and Vinyl", under `CDs/`. About 1,800 lines.
  Stated requirements: Python 3.9, PyTorch 1.13, CUDA 11. Also needs
  scikit-learn, tqdm, tensorboardX.
- Input: a text file with lines `user@item@rating@timestamp`. Ratings are
  ignored: every interaction becomes 1 (implicit feedback only).
- `scripts/preprocessing/amazon_dataset_preprocessing.py`: per-user random split
  70/10/20 (train/val/test), then it ADDS simulated noise to the training matrix:
  for each user, as many random non-interacted items as the user has test items.
- `scripts/train_base_amazon.py`: base model is a one-hidden-layer autoencoder
  (items -> 50 -> items) trained on the dense user x item matrix. Defaults: lr
  1e-3, weight decay 1e-3, 200 epochs, batch 256, dropout 0.1,
  weight_confidence 24, early stop 10, rec_k 20. The best epoch is chosen with
  `rec_dataset.test_data`.
- `scripts/svv_fastshap.py`: trains a FastSHAP explainer (items -> 256 -> 256 ->
  items; lr 1e-1, eff_lambda 0, batch 256, num_samples 32, max_epochs 300,
  validation_samples 32, additive normalisation) and saves
  `fastshap_results/NDCG_fastshap_values_origin.npy`: a dense user x item matrix
  of Shapley values, zero where there is no training interaction. This is the
  per-interaction score we need.
- `scripts/svv.py`: for each user sets to zero the n lowest-valued training
  interactions, with n = number of that user's test items (so it removes exactly
  as many interactions as noise items were injected), and retrains the
  autoencoder for 5 seeds. There is no pruning-ratio hyperparameter.
- Hard-coded: GPU id '4' (`--cuda`), GPU on by default, relative paths.

Consequences for us:
- Implicit only. On explicit datasets SVV sees binarised interactions; say so.
- It materialises the dense user x item matrix on the GPU. Compute
  users x items per dataset first; skip datasets where this does not fit and
  list them.
- The Shapley values come from their autoencoder, not from the RecBole models.

Steps:
A. Reproduce (credibility check). In a separate venv, run their three scripts
   unchanged on the CDs example (only `--cuda` set to a free GPU). Report the
   Recall/NDCG they print for the base model and after SVV, and the run time. If
   SVV does not improve on the base model here, report that and continue.
B. Write `svv_scores.py` in this repo. For one dataset it must:
   - take `global_train_df` from
     `cache/difficult_ratings_<dataset>_v4_per_user_temporal.pkl`; the test
     interactions are never read;
   - build the binarised training matrix; hold out 10% of each user's training
     interactions at random as validation for the autoencoder's early stopping
     and model selection (their code uses the test set for this; we must not);
   - NOT inject their simulated noise;
   - train their `BaseRecModel` and their FastSHAP explainer by importing from
     `external/SVV/CDs` with their default hyperparameters listed above;
   - write `cache/external_scores/svv_<dataset>.csv` with columns
     `user_id, item_id, score` (original ids; score = Shapley value; higher =
     kept first), plus the scoring time and peak GPU memory.
   Record every deviation from their pipeline (the three above are intended).
C. Sanity checks on two datasets (one implicit, one explicit) before the rest:
   - `run_baselines.py` prints the share of training interactions matched to a
     score; it must be close to 100%;
   - planted noise: add to each user's training set 20% random non-interacted
     items, recompute the SC score, `loss_pruning`, `svd_residual` and SVV, and
     report for each the share of planted items among each user's lowest-scored
     20% (random = 20%);
   - Spearman correlation of the SVV score with the SC score, `loss_pruning`
     and `svd_residual` over training interactions.
D. Run it through the same pipeline; only the missing strategy is trained:
   `python run_baselines.py --external svv --baselines`
E. In `BASELINES_RESULTS.md`, report SVV in the same tables as the other
   strategies, the datasets it covers and why others were skipped, the results
   of A and C, and its scoring time per dataset next to the time of the SC score.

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
1. T-CE and R-CE (Wang et al., "Denoising Implicit Feedback for Recommendation",
   WSDM 2021, pp. 373-381). Use the AUTHORS' CODE:
   https://github.com/WenjieWWJ/DenoisingRec, commit 451779a. No licence file:
   clone into `external/DenoisingRec/` at run time, keep `external/` ignored, and
   do not commit their files or patched copies. Read on 2026-12-01, not run by us.

   What the code is:
   - `T_CE/` and `R_CE/`, each with `main.py`, `loss.py`, `model.py` (GMF,
     NeuMF-end), `data_utils.py`, `evaluate.py`, `inference.py`. Data and training
     logs for Adressa, Amazon-book and Yelp are included (220 MB).
   - Stated environment: Python 3.7, PyTorch 1.4. Expect small compatibility
     patches on a current PyTorch (`reduce=False`, `np.argsort(tensor).cuda()`,
     hard-coded `.cuda()`); list every patch.
   - T-CE loss (`T_CE/loss.py`, about 10 lines): per-sample BCE-with-logits over
     the batch; the loss is multiplied by the label so sampled negatives sort
     first; the samples are sorted by that value and only the first
     `int((1 - drop_rate) * batch_len)` are kept; the update uses the mean BCE of
     the kept ones. So only observed interactions are ever dropped.
   - Drop-rate schedule (`main.py`): linear from 0 to `drop_rate` over
     `num_gradual` ITERATIONS, then constant.
   - R-CE loss: BCE weighted by `sigmoid(y)^alpha` for positives and
     `(1 - sigmoid(y))^alpha` for negatives (the paper's beta is `--alpha` here).
   - Defaults: drop_rate 0.2, num_gradual 30000, lr 0.001 (Adam), batch 1024,
     10 epochs, factor 32, 1 negative per positive, top_k [50, 100], seed 2019.
     Model selection by validation loss every `eval_freq` = 2000 iterations.
   - Data format, integer ids from 0: `<name>.train.rating` and
     `<name>.valid.rating` with lines `user<TAB>item<TAB>flag` (flag is their
     false-positive label, used only for logging: write 1), and
     `<name>.test.negative` with lines `user<TAB>item` (the test positives).
     Ratings are not used: implicit feedback only.

   Scale problem to handle and report: with about 100k interactions and batch
   1024 there are roughly 200 iterations per epoch, so 10 epochs is about 2,000
   iterations. With the default num_gradual = 30000 the drop rate would never
   exceed about 1%, and the model would be evaluated at most once. Their Yelp run
   has about 28k iterations in total, so num_gradual = 30000 means "ramp over the
   whole run". Keep that proportion: search num_gradual over the same fractions of
   the total iteration count as the paper's {1k, 5k, 10k, 20k, 30k} are of 30k,
   search drop_rate in {0.05, 0.1, 0.2} and R-CE alpha in
   {0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1.0}, set `eval_freq` to once per epoch, and
   choose the number of epochs on validation loss. Tune on validation data only.
   Set top_k to [10, 20] to match our metrics. Record all of this.

   Write `tce_official.py` in this repo (it may call their scripts as
   subprocesses or import their modules from `external/`). It must:
   a. export a dataset's split in their format: our training split, a validation
      set held out from it (10% of each user's training interactions), and our
      test interactions as the test positives;
   b. as a FULL-DATA COMPETITOR, inside their code base, for GMF and NeuMF-end:
      normal training (`--drop_rate 0`), T-CE and R-CE on 100% of the training
      data; and normal training on the SC-Low, Random and `tce_selection` subsets
      at 30% and 50%. Report Recall and NDCG at 10 and 20 and the gain of each
      over normal training on all the data. Everything in this comparison is
      trained and evaluated by their code, so the numbers are comparable with each
      other and not with the RecBole tables;
   c. as a SELECTION RULE: from the normally trained GMF, compute the CE loss of
      every training interaction and write
      `cache/external_scores/tce_official_<dataset>.csv` (`user_id, item_id,
      score` with original ids, score = minus the loss). Then
      `python run_baselines.py --external tce_official --baselines`. Report the
      Spearman correlation between this score and our numpy `tce_selection`
      score; if they agree, the official one is the baseline of record.
   d. sanity check: reproduce one of their released logs (for example GMF with
      T-CE on Yelp) and report their number and ours.

   Optional, only if time allows: port the 10-line T-CE loss into RecBole's NeuMF
   to also compare under our own training pipeline.
   Evaluation caveat to report, not to fix: the paper measures gains on a CLEAN
   test set, from which false-positive interactions (rating < 3, or dwell time
   < 10 s) were removed. Our test set is leave-one-out over all interactions. For
   the explicit datasets, additionally report every strategy on the subset of test
   users whose held-out interaction has rating >= 3.
2. DCF (He et al., "Double Correction Framework for Denoising Recommendation",
   KDD 2024; code github.com/bruno686/DCF, stated requirements torch 1.8.1,
   numpy 1.19.5). It is a sample-dropping method that extends T-CE: it judges a
   sample by its loss over time and re-uses hard samples. Clone it into
   `external/DCF/` (not into this repo), read its loss code, and implement it
   inside RecBole next to T-CE if the loss is self-contained. If it depends on
   their training loop, say so and instead run their pipeline on our splits
   (their base model with and without DCF, and their base model on our SC-Low
   subsets), reporting relative gains within their code base only.
3. SVV at its own operating point. The paper (Sec. 5.1.4) fixes the pruning
   ratio at k = 20% for every pruning strategy ("the base model parameters and
   the data pruning ratio were kept constant across all methods"). The released
   code implements this as: per user, remove as many interactions as noise items
   were injected. So prune the lowest-valued 20% and keep 80%, then train with
   our pipeline.

Runs, per dataset and algorithm, same split and test set as `run_baselines.py`:
   a. normal training on 100% of the data (already produced: the `full` run);
   b. T-CE, R-CE and DCF on 100% of the data;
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
   - the hyperparameters used for T-CE, R-CE, DCF and SVV, and a sanity check that T-CE
     reproduces a gain over normal training on at least one dataset from its
     paper (or state that it does not on our data).
Before the full run, test on one dataset and report the design back if anything
in this section cannot be done as written.

Baseline set and its precedent: the SVV paper (Table 2) compares data-pruning
strategies Random, Pred (reconstruction error), Sim (item similarity), ADT-R,
ADT-T and DCF. Ours now covers the same set: Random, `svd_residual` (role of
Pred), `item_similarity` (Sim), R-CE, T-CE, DCF, plus SVV itself and the
popularity, degree and temporal rules.

Protocol precedent (SVV paper, Sec. 4.3 and 5): every baseline there, including
ADT-T, ADT-R and DCF, is used as a DATA-PRUNING strategy: it ranks interactions,
the bottom k = 20% are removed, and the same base model is retrained. That is our
"selection rule" comparison. The paper also injects k% random non-interacted items
per user and reports, per strategy, the share of injected noise found among the
pruned interactions (its Table 3). Report the same table for every score we have
(SC, the `selection_baselines.py` rules, `tce_official`, SVV) on all datasets: it
needs no training. `local_trial.py` (added 2026-12-01) computes it together with
an EASE-based check, without RecBole.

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

3. Hold-out order. `temporal_holdout_split` does not sort by timestamp: it holds
   out each user's LAST ROW of the dataframe. `preprocess_data_balanced` sorts by
   user and timestamp at the start, but when the filtered data exceeds the target
   it calls `df.sample(...)`, which shuffles the rows. For those datasets the
   "temporal" leave-one-out is a random leave-one-out. Report, per dataset,
   whether the held-out interaction is the user's most recent one.
