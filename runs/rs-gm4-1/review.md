# Review: rs-gm4-1 (idea gm-4, covariate-shift sequence weights, tau 0.5, on cons-ep6-1)

Reviewer verdict: **accept_with_caveat**. The run is a valid, clean negative result. Caveats: vault_X features were
used to fit the weights (human approved, outside D6), so this run's sealed vault score is transductive. The
constraint flag is a node artefact. Lessons: L-18 (new), L-13, L-4, L-9.

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | `git diff 970f168 d77a284 -- src/`. New src/shift_weights.py computes 448 per-sequence summaries (mean, std, mean \|diff\|, change fraction per column). It fits a LightGBM train-vs-vault classifier, cross-fitted over 5 folds: train seqs keep their chain-grouped train_folds, vault seqs get random folds. The weight is clip(((p/(1-p))*n_tr/n_va)^tau, 0.2, 10), then mean-1 over the 9281 fit seqs. In src/train.py, loss_fn multiplies each sequence's wmse terms by its weight in both the numerator and the normaliser (self-normalised). src/main.py loads `seq_weights`, asserts shape (9537,), renormalises over tr_idx and logs ESS 2219.9. src/data.py BatchLoader(return_idx) yields the sorted batch indices `b`. X[b] is read in the same sorted order, so the weights line up with the rows. The RNG calls are unchanged, so the data order matches the parent. config.json = the parent config + seq_weights (runs/rs-gm4-1/shift/weights_tau0.5.npy) + shift_tau 0.5. This matches the stated idea and the brief's tau rule (ESS >= 2000). |
| Base code | 970f168 (exp/speed-1): training is the same as the parent's 6a73f0a, plus the no-op NaN guard. `seq_weights` raises if combined with `full_labels`. The worktree wt/rs-gm4-1 is clean at HEAD d77a284 = record git_ref. |
| Leakage: labels | None. shift_weights.py reads only `load_split("train")` and `load_split("vault")`. For vault, load_split returns X and ids only, with no y and no mask. The train labels are not touched by the classifier. shift/diag.py reads data/dev meta.json and train_folds.npy (allowed) and the run's own summaries. shift/parent_val.py scores both checkpoints on the 256 internal-val train seqs with train labels. |
| Leakage: vault/search features used for fitting | **Yes, by design, human approved.** vault_X features fit the adversarial classifier that sets the training weights. search_X is not used. Consequence: the sealed vault score of rs-gm4-1 is transductive, not a clean holdout, because the weights were tuned toward these exact vault sequences. Do not use it in final selection. The search score is unaffected. |
| Leakage: future / target info / identity | No new inputs. The weights act only on the training loss, and inference is unchanged. seq_ix / identity are not used as features: the weights are per-sequence, but they come from feature summaries and never enter the model. |
| Cross-fitting | Every train p is out-of-fold under the chain-grouped folds. Vault folds are random, so vault-side AUC can be slightly optimistic through chain neighbours. Vault p is never used for weights, and the OOF AUC 0.994 matches the earlier ~0.99. |
| Label access (diff/logs) | No references to the sealed directory, data/splits/, search_y, vault_y, WF_LABELS or the vault mask. The only `full_labels` mention is the guard. launch.log: all commands ran through bin/launch with cwd wt/rs-gm4-1. The CPU jobs were gpu=none; the self-check is the standard eval/run_solution.py on vault_X features. |
| Scorer | score.json from bin/score: parity_max_abs_diff 9.1e-6 (tol 2e-3), artifact 0.84 MB, peak 142 MB. solution.py is byte-identical to cons-level-1 (md5 0e77f85f...), and model.onnx is 947,906 B. The self-check gives deterministic=true. |
| Constraints | constraints_ok **false**: 71.9 us/row, projected 3966 s. **Node artefact** (shared Xeon 6248R): the same graph measures 30.7 us/row on the 8470. Not counted against the run. |
| Artifacts | shift/summ_train.npy (17 MB) and summ_vault.npy (3.4 MB) are regenerable caches and could be deleted. The weights and p_oof are small. |

## Results (score.json vs cons-ep6-1)
- search 0.43306: **-0.0057 = -5.0 noise_std**, paired chain CI [-0.0079, -0.0033] (sd 0.0012), significant=false.
  t0 -0.0059, t1 -0.0055.
- masked 0.55249 (**-0.0042**), vault_mix 0.49024 (**-0.0049**). Per unit (0.125/0.241/0.469/0.657): -0.0028 /
  -0.0072 / -0.0075 / -0.0082.
- vs the current best xo-gm1-sig4-1 (0.43883): -0.0058. vs cons-level-1 (0.43978): -0.0067.
- Hypothesis (masked and vault_mix >= +0.003, all-rows >= -0.002): **refuted** on all three. All three kill lines
  were hit.
- Internal val (like-for-like, shift/parent_val.json): unweighted -0.0074, vault-weighted view -0.0054 (ESS 89).
  The vault-tilted views fall almost as much as all-rows, so the tilt bought nothing back.
- Weights: 79% of fit seqs sit at the lower clip, max 29.8, ESS 0.24. The balance check closes only about a quarter of
  the summary-level gap (mean SMD 0.268 -> 0.202). With AUC 0.99 there is almost no overlap.
- Bearing on brief F4.2 / F1.1: this is the "upweight the most vault-like train chains" half of F4.2, and it is
  negative. The F1.1 theory (a feature-only weight leaves the optimum unchanged and only adds variance) is consistent
  with the result. Only the "oversample the real labelled valid sequences, mildly" half of F4.2 remains (L-18).
