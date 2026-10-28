# Review: con-sig3-1 (sig-3, epoch-preserving time-compression augmentation, contrarian)

Reviewer verdict: **accept_with_caveat**. The audit is clean: training-only change, inference byte-identical to
the parent, no deleted-row label is used, kept rows keep their own labels, no label access, parity 1.2e-5,
deterministic, 32.6 us/row. The kill criterion is **met** (masked +0.0002 and vault-activity-reweighted
+0.00005, both far below +0.005). Caveats: (1) src/data.py was modified at 12:00:23, about 10 minutes after the
training launch (11:49:48), so the committed thin_batch may not be byte-identical to the one that trained. This
affects reproducibility only, not validity, because inference does not use it. (2) The thinning draws share the
loader's shuffle RNG, so batch order differs from the parent after epoch 1. (3) The augmentation is weak (about 11%
of rows deleted), and there is one seed. Lessons: L-11 (new); L-4 and L-10 updated. Also cited: L-5, L-6, L-9.

Parent: cons-gm1-2 (f7b3921; 2x128 GRU, raw inputs, wmse + 0.1 pooled Pearson, seed 2). Run: f0d54a6 on
exp/con-sig3-1 (wt/con-sig3-1, HEAD = git_ref, clean). Current best: xo-gm1-sig4-1 (0.43883, 3-seed mean 0.4368).

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | Pass. Config = parent + `thin_q: 0.5`, and nothing else changed. src/ diff f7b3921..f0d54a6: `event_rows`, `thin_batch` and a `thin_q` option in BatchLoader (src/data.py), plus a 5-line change in src/train.py that adds the `valid` mask to the loss mask. Per sequence q ~ U(0, 0.5). Each quiet row at step >= 99 is deleted with probability q, where quiet means no change in cols 0-21, 44-51, 52-73 or 96-103. Warm-up rows and event rows are kept. A fresh draw per batch means the thinning is resampled every epoch. This matches sig-3, which says to keep the warm-up whole. |
| Labels of deleted and kept rows | Pass. `yo[b, :len(k)] = y[b, k]` with k = flatnonzero(keep), so every kept row carries its own label in original order. Deleted rows' labels are never copied. Padding is zeros and is excluded by `valid`. Warm-up rows are always kept, so compacted index >= 99 is exactly the set of kept required rows. The loss mask is (index >= 99) AND valid, and both wmse and pooled_wpearson use this mask. tests/test_thin.py checks all of these properties on synthetic data and on 2 real train sequences ("ok" in stdout.log). |
| Causality | Pass. The model is the parent's unidirectional GRU. Right padding cannot affect earlier outputs. `event_rows` compares row t with t-1 only. A deleted quiet row repeats its predecessor's event columns, so the change pattern of the kept rows is exactly the original. Volume and a-column deltas of deleted rows are merged into the next kept row, which is the intended compression. |
| Inference unchanged | Pass. submission/solution.py is byte-identical to runs/cons-gm1-2/submission/solution.py (diff, checked by the reviewer). The predict-path BatchLoader (src/train.py:51) has no thin_q. Internal val and all preds use full sequences. |
| Fitting outside train / target in features | Pass. There are no fitted statistics. Training stays on train minus the 256 internal-val seqs (split_indices unchanged). scripts/explore/sig3_val_breakdown.py reads vault features (cols 0-21, no labels) only to get an activity-quintile mix for a diagnostic reweighting of internal val. That is post-hoc evaluation and follows agg-sig2-1's precedent, so it is acceptable. |
| Label access | Pass. The diff (src/, tests/, scripts/explore/) has no secure-dir, sealed, eval/, data/splits/, search_y or vault_y references. launch.log lists only the tests, the explore scripts, src.main probe/all and eval/run_solution.py. |
| Scorer and constraints | Pass. score.json is present with constraints_ok=true. Parity 1.2e-5, 32.6 us/row (projected 1285 s, scored after the timing fix 997aa76), 0.68 MB, peak 142 MB, deterministic. |
| Provenance | Pass with caveat. The config_hash fa178c18e881 matches in train.log and train_meta.json. The worktree is clean at f0d54a6. **Caveat:** src/data.py mtime is 12:00:23, during the training run (launch 11:49:48, preds 12:11:04). scripts/explore/sig3_time_thin.py was launched at 11:56 and again at 12:00:26, which suggests a thin_batch edit between the two runs. A re-run of the committed code may not reproduce this exact model. Inference is unaffected. |
| Significance | vs parent: search 0.43233 vs 0.43165, **+0.0007 = 0.60 noise_std**, paired chain CI [-0.0005, +0.0019] (sd 0.0006), not significant. Masked 0.55290 vs 0.55268, +0.0002. Per unit: +0.004 / -0.0005 / +0.0016 / -0.0014. Internal val -0.00001 (seq-bootstrap SE 0.0009). vs current best xo-gm1-sig4-1: -0.0065 search (-5.7 noise_std) and -0.0037 masked. The run has no innovation inputs, by design of the contrarian arm. |

## Kill criterion: met
The sig-3 kill criterion is: masked-search and vault-activity-reweighted gains both < +0.005, or an all-rows drop
of more than 0.008 without a matching masked gain.
- Masked +0.0002. Vault-activity-reweighted (internal val) +0.00005. Both are well below +0.005, so the idea is
  killed.
- All-rows search did not drop (+0.0007), so the second leg does not apply.
- Top activity quintile (internal val) +0.0007. Every activity quintile and every steps-since-change bin is within
  +-0.0016 of the parent.

## Notes
- The paired sd of 0.0006 is the smallest recorded on split_v2. This was an augmentation-only change with the same
  seed and the same epoch-1 batch order. Recorded in L-4.
- The augmentation is weak by construction. Quiet rows are 43% of train rows, E[q] = 0.25, so about 11% of rows
  are deleted on average (0-21% per sequence). That moves the per-step event share from about 0.57 to 0.64,
  which is the vault level (0.62). Because it reaches vault's event rate, it is a fair test of the stated premise,
  which is to match vault's step-clock dynamics. Only a larger q_max is untested, and internal val shows no trend
  that would justify it.
- Training cost: 111 s/epoch vs 48 s for the parent, from the per-sequence Python loop in thin_batch. This is
  irrelevant now that the idea is killed.

## Comparison with the current best (the comparative lesson)
Three structurally different event-time ideas now all give about 0: sig-2 (held event-clock state, L-10), sig-3
(this run) and hft-2 (agg-hft2-1). Recorded as **L-11**.

## Recommendation
Close sig-3. Do not retry it with a larger q_max unless there is a new argument that the step clock, rather than
the information content, limits the GRU. Both sig-2 and sig-3 targeted the train-to-vault activity shift, and
neither moved the vault-activity-reweighted score (L-11).
