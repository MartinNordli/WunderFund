# Review: cons-sig4-1 (sig-4 run 1: AR(1) innovation inputs + 3 exact event bits)

Reviewer verdict: **accept_with_caveat**. The audit is clean, and the gain over the same-seed mse parent is
significant on all-rows search. The caveats:
- One seed.
- The masked gain (+0.0049) sits at the idea's +0.005 kill line and has no CI.
- Inference cost rises by 40% (45.8 us/row).
- The node is 0.011 below the current best, cons-gm1-1 (wmse), because the gain was measured on an mse parent.

Lessons: L-7 (new), L-8 (new), and a data point added to L-4.

Parent: baseline-gru-v2-s2 (7dfb353). Run: 6a73f0a on exp/cons-sig4-1, wt/cons-sig4-1. The worktree is clean.

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | Pass. The config differs from the parent's only in `"model": "gru_innov"`. The diff adds `src/features.py`, `src/models/gru_innov.py` and `src/solution_innov.py`, plus a 3-line hook in train.fit and an optional `solution_files()` hook in export.py. The GRU input is [x \| e \| 3 bits] = 227. The trunk (StackedGRU 2x128), loss (mse), seed, schedule and epochs match the parent. The a2/a3 deconvolved driver is omitted, and logs/precheck.json justifies this: incremental R^2 <= 0.0004 on \|t\| and 0 on the signed residual, and the unsmoothed driver is linear in x and e. |
| Deviation: AR(1) intercept c_j | Accepted. With c = 0 the formula is the brief's. With c, e has zero mean on train, so slow-reverting columns with a non-zero mean do not get a constant offset. The affine change only re-centres an input, so it creates no leakage. |
| Constants fitted on train only | Pass. `fit_constants(X, train_idx)` runs inside `fit()` with `tr_idx` from `split_indices` (train minus the 256 fold-0 internal-val seqs). It uses 512 seqs, 10.24M pairs, seed 0, and the log line in train.log matches. Reviewer re-check (logs/review_check.json): val_in_tr = 0, and a refit of `fit_ar1` on the same tr_idx reproduces phi, c and 1/sigma exactly. input_constants.json equals the model.pt buffers exactly (max diff 0.0). The OOF stage would refit the constants per fold inside `fit()`, which is correct for stacking. |
| Causality: torch path | Pass. `features()` builds prev_seq = [carried prev, x[:, :-1]]. Only the previous row is used, with no centred or negative shifts. seen = 0 on the first row of a sequence, which zeroes both e and the bits. Chunked prediction carries (h, prev, seen), and the implementer's test shows chunked = full (diff 0.0). Each batch row is one sequence, so state never crosses sequences. |
| Causality: solution.py | Pass. On a new seq_ix it zeroes the GRU states and v[NF:] (e and bits). Otherwise it computes e and the bits from `self.prev` (the previous row of the same sequence), then sets prev = x. seq_ix is used only for the reset, never as a feature. submission/solution.py is byte-identical to src/solution_innov.py at 6a73f0a. |
| Event-bit column ranges | Pass. In data/dev/meta.json, cols 0-21 = i0_p0..p21, 52-73 = i1_p0..p21, and 44-51 = i0_dp0..3 and i0_dv0..3. Rates on rows 99+ of 32 train seqs: 18.5% / 10.0% / 33.2%. |
| Target information in features | Pass. Labels enter only the loss and the internal-val monitor. The precheck reads train labels and the s0 GRU held-out preds on the 256 internal-val train seqs only. |
| Normalisation over whole sequences | Pass. None. The constants are global and fixed. |
| Label access | Pass. The diff has no references to the secure dir, eval/, data/splits/, search_y, vault_y or the vault mask. The only eval/ use in launch.log is eval/run_solution.py self-checks on search features, which read no labels. |
| Scorer and constraints | Pass. score.json: constraints_ok true, parity_max_abs_diff 5.2e-6 (tolerance 2e-3; 4 vault seqs in one worker, so the reset path is exercised), deterministic true, 45.8 us/row (budget 68), runtime 1803 s projected (budget 2700), artifact 0.84 MB, peak 128 MB. The submission was re-exported twice after the preds (13:45, 13:46) from the same ckpt (13:37). The scorer's parity check and zip (13:48) come after the last export, so the deployed artifact is the one that was checked. |
| Significance | search 0.42030 vs 0.41276: +0.0076, gain_norm 6.6, paired chain CI [+0.0042, +0.0108] (sd 0.0017), significant true. Masked 0.54058 vs 0.53564: +0.0049. |

## Kill criterion
The criterion is "run-1 gain < +0.005 on both search scores". It is not met, because all-rows is +0.0076 with a CI
whose lower bound (+0.0042) is near the threshold. Masked +0.0049 sits on the line and has no CI. The masked
score covers fewer rows, so it is noisier. Its sign agrees with the all-rows gain, and so does the internal val
(+0.011 at the best epoch, positive at every epoch). The run-2 criterion is moot, because the precheck dropped the
driver.

## Plausibility (surprise rule: gain > 3x noise_std)
I found nothing artefactual:
- The paired sd (0.0017) is lower than for the loss changes (0.0029), as expected for an input augmentation on the
  same seed.
- The gain is uniform per unit: +0.010 / +0.011 / +0.010 / +0.009 on 0.125 / 0.241 / 0.469 / 0.657.
- The internal val shows a similar gain from epoch 1.
- The implementer's guess that the price innovations saturate at the +-5 clip is wrong. The clip binds on only
  0.1-1.1% of entries, so e is a rescaled difference. A uniform gain fits a generic "difference features help an
  8-epoch GRU" effect.

## Comparison with the current best (cons-gm1-1, wmse)
- This run is 0.011 lower on search (0.42030 vs 0.43126) and 0.012 lower on masked (0.5406 vs 0.5524). No paired CI
  exists for that pair.
- The two changes are orthogonal (input vs loss), and their per-unit footprints differ, so the crossover
  (xo-gm1-sig4-1) is the right test.
- If they stack, the combined node costs 45.8 us/row against 33.5. Before adding more features, apply the cheaper
  front-end ideas in L-8.

## Recommendations
- No seed rerun is needed now, because this is not the current best. If the crossover becomes the best, the
  ablation it needs is wmse without innovations, which is cons-gm1-1 itself, so it is already available.
- An ablation of bits vs innovations would show which part carries the gain. The 3 bits are almost free, and the
  112 innovations carry most of the cost.
