# Review: cons-gm1-1 (gm-1 variant A, |clip y|-weighted MSE)

Reviewer verdict: **accept_with_caveat**. The caveat is that this is one scored seed. The seed reruns rev-gm1-s0
and rev-gm1-s1 have been trained and are waiting for scoring. Their internal val already repeats the +0.020. Lessons: L-5 (new), L-4 (data point added).

Parent: baseline-gru-v2-s2 (7dfb353). Run: 5e0f98e, wt/cons-gm1-1.

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | Pass. `git diff 7dfb353 5e0f98e` touches only runs/cons-gm1-1/config.json. The config differs from the parent's in exactly one key: `"loss": "mse"` -> `"wmse"`. src/ is byte-identical. `loss_fn(kind="wmse")` weights squared error on clip(y) by mask * \|clip y\|, which is the f* estimator of I-1, as the gm-1 hypothesis states. The seed (2), data order, OneCycle schedule, 8 epochs and best epoch (8) match the parent. |
| Future information / causality | Pass. The model is the same unidirectional 2x128 GRU (src/models/gru.py, unchanged) with no feature engineering or normalisation. The ONNX step wrapper is stateful, one row at a time. |
| Target information in features | Pass. Labels enter only the training loss. |
| Fitting outside train | Pass. The fit uses train-split rows only (main.split_indices: train minus 256 fold-0 internal-val seqs). search_X/vault_X are used only in stage_predict. |
| seq_ix / identity as feature | Pass. None. |
| Label access | Pass. The diff has no references to the secure dir, eval/, data/splits/, search_y or vault_y. The only eval/ reference in the logs is the implementer's runtime self-check, eval/run_solution.py on search features (image infer, gpu none, `--seqs 0 --determinism`), which reads no labels. |
| Scorer and constraints | Pass. score.json exists: constraints_ok true, parity_max_abs_diff 8.9e-6 (tolerance 2e-3), 33.5 us/row (budget 68), runtime 1319 s projected, artifact 0.68 MB. submission/solution.py is identical to the parent's and to src/solution_template.py. The self-check reports deterministic true. |
| Significance | search 0.43126 vs 0.41276: +0.0184, gain_norm 16.2, paired chain-bootstrap CI [+0.0124, +0.0242], sd 0.0029, significant true. |

## Is the size plausible?
Yes. This is a protocol surprise (gain_norm > 3), but every check points to a real effect, not an artefact:
- There is no code change, so this run cannot have a new leakage path. The inference graph is the parent's
  architecture with new weights.
- The independent internal val (256 train seqs, not search) shows the same gain: +0.0199 at epoch 8. The run
  is above the parent at every epoch.
- Prior: I-1 measured +0.0144..0.0163 for weighting on ridge/LightGBM. The GRU gains slightly more. That fits a
  model that can also move its per-sequence level, and the unweighted fit shrinks zero-heavy sequences (I-1:
  corr +0.63).
- The per-unit pattern follows the mechanism. The 0.657 group gains +0.028; I-3 found it over-dispersed and
  biased under an unweighted fit. The 0.241 group gains +0.013, and the 0.125 and 0.469 groups gain +0.004 and
  +0.001.
- Masked (g_A emulation) gain +0.0168 keeps 91% of the all-rows gain. I-16 measured 78% under g_A for ridge and
  predicted shrinkage, so the size is in line with g_A. g_B, where I-16 saw the weighting gain fall to 1 SE, is
  not a scorer output, so that risk cannot be checked here.
- The gain is 16 noise_std, but only 6.3 paired-bootstrap sd (L-4). Read it against the paired sd.

## Ablation
The parent baseline-gru-v2-s2 is the ablation. The only difference is the loss key (same src, seed and schedule),
so the paired CI vs the parent is the ablation result.

## Seed verification (launched by the reviewer, GPU 0, sequential)
- rev-gm1-s0: config = this run's config with seed 0, parent baseline-gru-v2-s0 (paired same-seed mse).
- rev-gm1-s1: config = this run's config with seed 1, parent baseline-gru-v2-s1.
- Both were launched from the repo root, whose src/ is byte-identical to 5e0f98e (checked before each launch).
  record.json git_ref is 5e0f98e, with a provenance_note.
- Both finished: preds/search.npy, preds/vault.npy and submission/ are written. They are unscored.
- Internal val (training-split monitor only, not a scorer number) at the best epoch is 0.4271 (s0, epoch 8) vs
  0.4068 for the mse parent s0, and 0.4270 (s1, epoch 6) vs 0.4066 for s1. That is +0.020 for both seeds, the
  same as seed 2 (+0.020).
- Acceptance: both paired CIs exclude 0 with a mean gain of at least +0.010. If so, the caveat is lifted.
  If either is not significant, treat the gain as smaller than measured here.

## Notes for the loop
- From now on, use wmse as the default loss for regression heads. Measure new ideas against this node, not an
  mse parent (L-5).
- The lattice head (spec-sig1-1, L-3) was only +0.0029 vs mse, so it now trails this baseline. Combining it with
  the L-2 decode is not obviously useful.
