# Handoff: approximation check experiment

Instructions for the Claude Code session on the server that holds the datasets.
Written on 2026-11-26 from a separate session that has no access to the data.

## Context

The paper "Not All Interactions Are Equal: Structural Complexity in Recommender
Systems" is being prepared for ICML 2027. An ICDM 2026 reviewer asked for an
analysis of the approximation made in the method section ("SC via SVD").

The method (`structural_perturbation.py`):

1. Perturb the rating matrix M into M^P (shuffle a fraction `alpha*p` of values,
   relocate a fraction `(1-alpha)*p` of entries).
2. Compute the rank-k SVD of the perturbed matrix, M^P = U S V^T.
3. Keep U and V **fixed** and recompute only the singular values:
   `sigma_tilde_i = sqrt(sigma_i^2 + v_i^T (M^T M - M^P^T M^P) v_i) = ||M v_i||`.
4. M_tilde = U diag(sigma_tilde) V^T is compared with M on the perturbed entries
   (RMSE_SC); `d_spec = mean |sigma_tilde_i - sigma_i|`.

The assumption to test empirically is the fixed-vector one, written in the paper
as "Delta U ~ 0, Delta V ~ 0": the singular vectors of M^P are close to those of M.

`approximation_check.py` measures this. For every dataset and setting it reports:

- `sin_theta_mean`, `sin_theta_u_mean`: mean sine of the principal angles between
  the top-k right (V) and left (U) singular subspaces of M^P and of M. 0 = same subspace.
- `align_v_top`, `align_v_rest` (and `align_u_*`): |v_i(M) . v_i(M^P)| matched by
  rank, for the leading 10% of components and for the rest. 1 = vector unchanged.
- `offdiag_share`: share of the Frobenius norm of B = U^T M V that lies off the
  diagonal. B is diagonal exactly when the assumption holds.
- Secondary: `rel_err_uncorrected_mean` / `rel_err_corrected_mean` (sigma(M^P) and
  sigma_tilde against the exact sigma(M)), `d_spec`, `d_spec_exact`, `rmse_sc`,
  `rmse_sc_exact_sigma`, and timings.

Default setting: p=0.1, alpha=0.7, k=50. One-at-a-time sweeps over p, alpha and k,
seeds 42/43/44. See the module docstring for details.

## Rules

- Do not change the perturbation logic, `compute_perturbation_impact`, or anything
  in `structural_perturbation.py`.
- Do not edit any `.tex` file.
- Fixing environment, path or data-loading problems in `approximation_check.py`
  is fine. List every such change in the results note.

## Steps

1. `git pull`, activate the project environment.
2. Smoke test: `python approximation_check.py --quick`. Fix errors until it finishes.
3. Check which names in `CONFIG['datasets']` exist under `dataset/`. If the data is
   elsewhere, use `--data-path`. The paper uses 27 RecBole datasets; if more are
   available on this machine than the 24 in the list, add them to the list.
4. Confirm the run uses the paper's preprocessing. The script imports
   `preprocess_data_balanced` from `run_experiments.py`. If it prints
   "falling back to uniform random sampling", stop and fix the import.
5. Full run in tmux or with nohup:
   `python approximation_check.py 2>&1 | tee results/approximation_check.log`
   It checkpoints `results/approximation_check.csv` after every dataset.
6. Write `APPROXIMATION_CHECK_RESULTS.md` in the repo root containing:
   - datasets run and datasets skipped, with the reason;
   - the "Headline" block printed at the end of the run;
   - a per-dataset table at the default setting (`sweep == 'default'` in
     `results/approximation_check_summary.csv`) with: n_users, n_items,
     sin_theta_mean, sin_theta_u_mean, align_v_top, align_v_rest, offdiag_share,
     rel_err_uncorrected_mean, rel_err_corrected_mean, d_spec, d_spec_exact,
     rmse_sc, rmse_sc_exact_sigma;
   - how sin_theta_mean and offdiag_share change with p (median over real datasets);
   - the number of real datasets where rel_err_corrected_mean > rel_err_uncorrected_mean;
   - Spearman correlation across real datasets of sin_theta_mean with rmse_sc and
     with d_spec;
   - any change made to the script, and anything that looked wrong.
   Report numbers only; leave interpretation for the paper to the authors.
7. Commit and push the results. `results/` and `plots/` are in `.gitignore`, so
   force-add the outputs of this experiment only:

   ```
   git add APPROXIMATION_CHECK_RESULTS.md approximation_check.py
   git add -f results/approximation_check*.csv results/approximation_check_table.tex \
              results/approximation_check.log plots/approximation_*.pdf plots/approximation_*.png
   git commit -m "Approximation check: results"
   git push
   ```
