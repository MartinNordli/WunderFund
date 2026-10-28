# Review: cons-ema-1 (b-ema / brief A1: EMA of the weights on cons-ep6-1, conservative)

Reviewer verdict: **accept_with_caveat**. The audit is clean and the result is a valid null. The kill criterion is met.
- Search 0.43892 vs parent cons-ep6-1 0.43874: +0.00018 = +0.16 noise_std. Paired chain CI [+0.00001, +0.00035],
  sd 0.00009. significant=false (gain_norm < 2). The kill line was +0.0015.
- vs the current best xo-gm1-sig4-1 (0.43883): +0.00009 = +0.08 noise_std. Masked 0.55668 vs 0.55664 (+0.00004).
- Per unit (0.125/0.241/0.469/0.657): -0.00017 / -0.00008 / +0.00037 / +0.00015.

Caveats:
1. The CI lower bound is above 0, but only because the paired sd is tiny (0.00009). That sd is 8-15x below a
   same-seed schedule change (L-13: 0.0007/0.0013). The EMA changes the function so little that a +0.0002 shift is
   resolvable, yet it is far below any useful size. Do not read it as a win.
2. One seed, decay 0.998 only, 6-epoch OneCycle only.

Lesson: L-16 (new). Also cited: L-4, L-13, L-15.

Parent: cons-ep6-1 (6a73f0a; gru_innov 2x128, wmse, 6 epochs, seed 2). Run: ada6fc4 on exp/cons-ema-1 (base acdd9be =
speed-1 fast export). wt/cons-ema-1 HEAD = git_ref, and src/ is clean.

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | **Pass.** Config = parent + `"ema": 0.998`. The diff acdd9be..ada6fc4 touches src/train.py (+33 lines: an `EMA` class, an update after every `opt.step(); sched.step()`, a val pass on the EMA weights, and a return of the EMA model at the end of the last epoch with no best-epoch pick) and src/main.py (+2 lines: also save ckpt/model_raw.pt). Decay d_t = min(0.998, (1+t)/(10+t)), 1746 steps. This is the hypothesis as stated. |
| Raw trajectory = parent | **Pass, verified.** ckpt/model_raw.pt vs cons-ep6-1/ckpt/model.pt: max abs diff **0.0** on every tensor. Per-epoch loss and val_wp equal cons-ep6-1's train_meta to every digit. The training code between 6a73f0a and acdd9be differs only by a NaN guard (train y has no NaN) and full-data paths that this config does not use. So the search diff is EMA alone. |
| EMA mechanics | **Pass.** The EMA copy is made after fit_constants. The phi/c/inv_sigma buffers are identical between model.pt and model_raw.pt. The model has no BatchNorm or running statistics, so nothing needs recomputing. flatten_parameters() after deepcopy keeps the same Parameter objects, so the zip over parameters() is aligned. The update uses no RNG. The EMA weights differ from the raw ones by 0.46% relative L2. |
| Future info / sequence identity | **Pass.** Model, inputs and inference graph are unchanged (unidirectional GRU, causal AR(1) front-end). There are no seq_ix features. |
| Fitting outside train | **Pass.** Input constants come from 512 train seqs, unchanged and byte-equal to the parent's phi/c/inv_sigma. Nothing is fitted on search/vault. |
| Label paths | **Pass.** The diff and the logs have no references to SECURE_DIR, eval/ labels, data/splits/, search_y, vault_y, WF_LABELS or full_labels. eval/run_solution.py was used only for the standard self-check on search X. |
| Scorer / constraints | **Pass.** score.json is present: constraints_ok true, parity max abs diff 6.7e-6, 31.3 us/row (runtime_s 1,725 projected), 0.84 MB, peak 144 MB, deterministic=true (self-check 33.0 us/row). submission/solution.py is byte-identical to src/solution_innov_fast.py (the speed-1 lean path). input_constants.json differs from the parent's only by the fast-path keys event_span/group_starts. preds/, ckpt/model.pt and the ONNX all come from the EMA model. |
| Significance | gain_norm +0.16, CI [+0.00001, +0.00035], significant=false. **Killed** (< +0.0015). |

## Reviewer check (runs/cons-ema-1/logs/review_check.py -> review_check.json; CPU, prediction files only, no labels)
Rows 99+, all seqs. RMS of the prediction difference against the parent cons-ep6-1:

| Shift vs parent | search | vault |
|---|---|---|
| EMA (this run) | 0.0094 | 0.0079 |
| Other seed (cons-ep6-2, seed 0) | 0.141 | 0.142 |
| 3-seed ensemble (ens-xo3-1) | 0.094 | 0.093 |
| corr(EMA shift, ensemble shift) | 0.03 | 0.05 |
| projection beta of EMA shift onto the ensemble shift | 0.003 | 0.005 |

The parent's prediction RMS is 0.68 (search). The EMA moves predictions by 1/15 of a seed difference and 1/10 of the
ensemble shift, in a direction almost orthogonal to the ensemble's. Within-trajectory averaging does not approximate
the seed ensemble.

## Interpretation
- Internal val EMA - raw: +0.0027 / +0.0037 / +0.0030 at epochs 1-3, then +0.0004 / +0.0005 / +0.00005 at 4-6. The
  EMA gain follows the learning rate. With pct_start 0.05 and cosine anneal, the LR is <= ~11% of peak over the last
  ~1.2 epochs (the EMA half-life is 346 steps, about 1.2 epochs) and falls to ~4e-9. In that window the raw weights
  already move slowly, so the anneal has done the averaging the EMA would do.
- Search confirms the internal-val reading: +0.0002 at the deployed checkpoint.
- The implementer's writeup matches the measurements. It states no search score.

## Verification runs
Not a new best: none were launched.
