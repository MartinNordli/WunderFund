# Review: xo-gm1-sig4-1 (crossover gm-1 + sig-4: wmse loss on the innovation-input GRU)

Reviewer verdict: **accept_with_caveat** (final, 2026-10-28, after the seed reruns were scored). The audit is
clean. The run beats both parents significantly on all-rows search, and at seed 2 the two gains add up exactly.
The seed reruns replicate the sign of the innovation gain on a wmse trunk at every seed and in every unit
group, but not its size. The caveats:
- Size: the 3-seed mean innovation gain on a wmse trunk is +0.0062 (seed sd 0.0033, SE of the mean 0.0019), against
  +0.0076 at seed 2. Only 2 of 3 seeds are individually significant: seed 0 gives +0.0025 with CI [-0.0017, +0.0065].
  This node is the best of the three seeds (0.4388 against a 3-seed mean of 0.4368), so expect about 0.002 less from
  it on fresh data than its search score suggests (selection bias).
- The masked gain has no CI: +0.0042 vs cons-gm1-1, and the 3-seed mean is +0.0048 (0.5569 vs 0.5521).
- The early internal-val peak repeats at every seed: best epoch 5 / 6 / 5 (seeds 0 / 1 / 2), against 8 / 6 / 8 for
  the wmse parents, with declines of 0.0019 / 0.0013 / 0.0026 after the peak while the train loss keeps falling. That
  is mild overfitting within the 8-epoch schedule (see Seed reruns).
- Inference costs 45-50 us/row, against 33.5 for cons-gm1-1 (+36%). That is under the 68 us/row budget. The reruns'
  constraints_ok=false (about 70 us/row) is a timing artefact of the scorer and not model cost (see Timing note).

Lessons: L-9 (new). Also cited: L-4, L-5, L-7 and L-8.

## Provenance (no writeup.md exists)
- The orchestrator ran this config-only crossover; no implementer was involved. The code is commit 6a73f0a
  (cons-sig4-1, model gru_innov). The 2x128 GRU takes 227 inputs: 112 raw, 112 AR(1) innovations and 3 event bits.
  The config is cons-sig4-1's with `"loss": "mse"` -> `"wmse"`, seed 2.
- launch.log shows cwd=/cluster/home/martnal/WunderFund/wt/xo-gm1-sig4-1, gpu 1, at 13:49:03. The worktree is on
  exp/xo-gm1-sig4-1 at HEAD 6a73f0a. `git status` is clean, and `git diff 6a73f0a -- src/` is empty. So the code
  that ran is exactly 6a73f0a's src/.
- The wmse branch of `loss_fn` at 6a73f0a is byte-identical to the one at 5e0f98e (cons-gm1-1).
  `git diff 5e0f98e 6a73f0a -- src/train.py` contains only the 3-line `fit_constants` hook. So this run combines
  exactly the two parents' changes.

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | Pass. config.json differs from runs/cons-sig4-1/config.json only in `loss` (mse -> wmse), and from runs/cons-gm1-1/config.json only in `model` (gru -> gru_innov). The seed (2), schedule, epochs, batch size, lr, val_seqs and grad_clip are identical. config_hash e02b55482dd8 matches the stdout and train_meta. |
| Code is 6a73f0a | Pass. The worktree is clean at 6a73f0a, launch cwd = wt/xo-gm1-sig4-1, and src/ diff is empty (see Provenance). |
| Leakage (future info, normalisation, seq_ix) | Pass, inherited. The src/ is identical to cons-sig4-1, whose review (runs/cons-sig4-1/review.md) audited causality in the torch and solution.py paths, train-only constants, the absence of whole-sequence normalisation, and seq_ix used only for the state reset. The loss change cannot leak: it reweights train rows by their own \|clip y\|. |
| Constants fitted on train only | Pass. train.log logs `input_constants` with n_seqs 512 and n_pairs 10239488, the same as cons-sig4-1. submission/input_constants.json is byte-identical to cons-sig4-1's (sha256 52ecfb81...), as expected: the fit is seed-0, on train only, and independent of the loss. |
| Target information in features | Pass. Labels enter only the loss and the internal-val monitor. |
| Label access | Pass. A grep of the worktree src/ for secure, sealed, eval/, splits, search_y and vault_y finds only docstrings. The command is plain `python -m src.main all`. |
| Fresh submission | Pass. submission/model.onnx sha256 55af342d... differs from cons-sig4-1's (1b1528b0...). ckpt/model.pt (13:56:02) precedes the preds (13:56:12/22) and the export, and the scorer's zip is from 13:56. solution.py is byte-identical to cons-sig4-1's (the same src/solution_innov.py). Parity 7.9e-6 between the scored preds and the row-by-row ONNX path shows that the exported model is the one that produced the preds. |
| Scorer and constraints | Pass. score.json: constraints_ok true, parity_max_abs_diff 7.9e-6 (tolerance 2e-3), deterministic true (logs/check_rowbyrow.json), 45.7 us/row, runtime 1800 s projected (budget 2700), artifact 0.84 MB, peak 127 MB. |
| Significance | search 0.43883. vs cons-gm1-1 (current best): +0.0076 = 6.65 noise_std, paired CI [+0.0041, +0.0111], sd 0.0018. vs cons-sig4-1: +0.0184 = 16.2 noise_std, CI [+0.0131, +0.0235], sd 0.0027. significant true. Masked 0.55664: +0.0042 vs cons-gm1-1 and +0.0161 vs cons-sig4-1. |

Bookkeeping note: the record's `gain_norm` (16.23) is measured against cons-sig4-1, the weaker parent. Against the
current best it is 6.65. If select_next.py rewards the arm with 16.2, the conservative arm is over-credited by
about 2.4x for this node.

## Ablation and additivity (the parents are the two single-change ablations)
The common base is baseline-gru-v2-s2 (mse, raw GRU, seed 2): search 0.41276, masked 0.53564.

| | all-rows | masked |
|---|---|---|
| wmse alone (cons-gm1-1 - base) | +0.0185 | +0.0168 |
| innovations alone (cons-sig4-1 - base) | +0.0075 | +0.0049 |
| sum of the single gains | +0.0260 | +0.0217 |
| observed (xo - base) | +0.0261 | +0.0210 |
| interaction | +0.0000 | -0.0007 |

- Equivalently, the innovation gain is +0.0076 on an mse trunk and +0.0076 on a wmse trunk. The wmse gain is
  +0.0185 on raw inputs and +0.0184 with innovations.
- Per unit (0.125 / 0.241 / 0.469 / 0.657): the additive prediction is 0.603 / 0.539 / 0.389 / 0.282 and the
  observed is 0.607 / 0.533 / 0.388 / 0.283. The deviations of +0.004 / -0.005 / -0.000 / +0.001 sit only in the
  two small groups (114 and 101 seqs), which are the noisiest.
- vs cons-gm1-1 per unit: +0.015 / +0.006 / +0.010 / +0.009. So the innovation gain stays spread across all
  groups, as in L-7.
- Removing either change costs about as much as that change added on its own: removing the innovations costs
  -0.0076 (cons-gm1-1), and removing wmse costs -0.0184 (cons-sig4-1). No further ablation run is needed.

## Plausibility (surprise rule: +6.7 noise_std vs the current best)
- The paired sd vs cons-gm1-1 (0.0018) matches the input-augmentation case in L-4 (0.0017), and the gain equals
  the single-change gain. I found nothing artefactual.
- Internal val (256 fold-0 train seqs): best 0.4358 at epoch 5, against 0.4261 for cons-gm1-1 (+0.0097) and
  0.4173 for cons-sig4-1 (+0.0185). This run is above cons-gm1-1 at every epoch (+0.024 at epoch 1).
- Earlier peak: internal val falls from 0.4358 (epoch 5) to 0.4332 (epoch 8). Neither parent declined after its
  peak by more than 0.0015. The scored checkpoint is the epoch-5 one, picked on train-split labels, so this is
  legitimate, but it is mid-schedule while the OneCycle LR is still decaying. The 0.0026 drop is within internal-val
  noise for 256 seqs, but if it repeats in the seed reruns, wmse + 227 inputs starts to overfit within 8 epochs, and
  a regularisation knob (weight decay or input dropout on e) is a cheap next mutation.

## Seed reruns (scored 2026-10-28)
- rev-xo-s0 (seed 0, parent rev-gm1-s0) and rev-xo-s1 (seed 1, parent rev-gm1-s1) are copies of this config with
  only the seed changed (I checked with `diff` against config.json), launched by the reviewer on GPU 0 on 2026-10-25.
- The code is 6a73f0a: no wt/rev-xo-s* worktree exists and main src/ lacks gru_innov, so the container command
  chdirs into wt/xo-gm1-sig4-1 with `env -C` before `python -m src.main`. launch.log shows this, the worktree
  is still clean at HEAD 6a73f0a, and `git diff 6a73f0a -- src/` is empty. This is recorded in each record.json
  provenance_note. solution.py (sha256 75b83c09...) and input_constants.json (52ecfb81...) are byte-identical to this
  node's, as expected.
- Audit: parity 9.0e-6 / 1.0e-5 (tolerance 2e-3), deterministic true (logs/check_rowbyrow.json), artifact 0.84 MB,
  peak 127 MB. The only constraint failure is the runtime projection, which is a measurement artefact (Timing note).
- Each is paired with the same-seed wmse raw-GRU model, so its paired CI measures the innovation gain on a wmse trunk
  at another seed.

| seed | run | search | masked | delta vs same-seed wmse parent, paired chain CI | significant | best internal-val epoch (val_wp) | parent best epoch (val_wp) | internal-val delta |
|---|---|---|---|---|---|---|---|---|
| 0 | rev-xo-s0 vs rev-gm1-s0 | 0.43373 | 0.55580 | +0.0025 [-0.0017, +0.0065], sd 0.0021 (2.2 noise_std) | no | 5 (0.4350); epoch 8 0.4331 | 8 (0.4271) | +0.0080 |
| 1 | rev-xo-s1 vs rev-gm1-s1 | 0.43781 | 0.55831 | +0.0086 [+0.0054, +0.0115], sd 0.0016 (7.5 noise_std) | yes | 6 (0.4375); epoch 8 0.4362 | 6 (0.4270); epoch 8 0.4267 | +0.0105 |
| 2 | xo-gm1-sig4-1 vs cons-gm1-1 | 0.43883 | 0.55664 | +0.0076 [+0.0041, +0.0111], sd 0.0018 (6.7 noise_std) | yes | 5 (0.4358); epoch 8 0.4332 | 8 (0.4261) | +0.0097 |

- 3-seed innovation gain on a wmse trunk: the mean of the paired deltas is **+0.0062** = 5.4 noise_std. The seed sd is
  0.0033, the SE of the mean is 0.0019 and the range is +0.0025 to +0.0086. The difference of the 3-seed means agrees:
  0.43679 - 0.43060 = +0.0062. Masked: +0.0033 / +0.0068 / +0.0042, mean +0.0048.
- Per unit (0.125 / 0.241 / 0.469 / 0.657) vs the same-seed parent:
  - s0: +0.010 / +0.003 / +0.003 / +0.003;
  - s1: +0.018 / +0.005 / +0.010 / +0.011;
  - s2: +0.015 / +0.006 / +0.010 / +0.009.
  All 12 are positive. The weak seed 0 is weak mainly in the two large groups.
- Internal val (256 fold-0 train seqs, which do not overlap search) ranks the three seeds the same way as search
  (s0 < s2 < s1: +0.0080 / +0.0097 / +0.0105). So the small seed-0 gain is a property of that model, not
  search-sampling luck.
- Seed noise grows: the sd of the xo search scores across seeds is 0.0027, against 0.0011 for the three wmse parents
  (= noise_std). Three points cannot pin this down, but a gain sd of 0.0033 means a single-seed comparison cannot
  resolve a +0.003 change on this trunk.
- One-seed caveat: **resolved in sign, weakened in size**. The gain is real: it is positive at 3/3 seeds, in 12/12
  unit cells and in internal val at 3/3 seeds, with a 3-seed mean 3.3 SE above zero. Its expected size is +0.006,
  not +0.0076.
- Overfitting signal: **confirmed**. All three innovation models peak at epoch 5-6 and then lose 0.0013-0.0026 internal
  val, while the train loss keeps falling (seed 0: 1.351 -> 1.326). The wmse parents peak at epoch 6-8 and lose at
  most 0.0003. Best-epoch selection on train-split labels is legitimate, but the scored checkpoints come from
  mid-schedule. A regulariser or a shorter schedule could recover some of the lost gain.
- Additivity: the interaction can only be measured at seed 2 (+0.0000), because no mse + innovation model exists at
  seeds 0/1. Across seeds: the 3-seed stack over the mse baseline is +0.0251 (0.43679 vs 0.41167). The sum of the
  single gains is +0.0264, from the 3-seed wmse gain (+0.0188) plus the 1-seed innovation gain on mse (+0.0076). That
  implies an interaction of -0.0013, which is well inside the seed spread of the single gains. There is no evidence
  of a sub-additive interaction.

## Timing note (measurement caveat, not a model constraint failure)
- Both reruns report constraints_ok=false: projected 2745 s / 2788 s (69.7 / 70.8 us/row) against the 2700 s budget.
  This node, with the identical solution.py and graph size, measures 45.7 us/row (first scoring) and 49.8 (re-scored
  today on vault, constraints_ok true).
- Cause (checked against eval/run_solution.py:52):
  - `feats = np.ascontiguousarray(X[r], dtype=np.float32)` runs on a C-order `<f4` memmap. The header of
    data/dev/search_X.npy is `{'descr': '<f4', 'fortran_order': False, 'shape': (1070, 20000, 112)}`, so the row is
    already contiguous float32 and numpy returns a view, not a copy.
  - The ~9 MB of pages are then faulted lazily from the network filesystem inside the timed step loop.
- Evidence (runs/tools/):
  - On the same rows, rev-xo-s0 measures 70.4 us/row cold and 45.4 on the repeat (search rows 101/503/907/1003;
    timing_revxo0_cold.json vs timing_revxo0_warm.json).
  - The scorer's own rows 22/351/689/841 re-timed at 47.1 us/row (timing_revxo0_det.json, deterministic true).
  - Rows 281/678/682/908 give 44.7 for rev-xo-s0 and 45.5 for this node (timing_revxo0_recheck.json,
    timing_xo_recheck.json).
  - The cold per-seq times also scatter (1.15-1.64 s), while the warm ones agree to within 1% (0.89-0.94 s). That is
    I/O behaviour, not compute.
- Conclusion: the model costs about 45-47 us/row, projecting to about 1800-1900 s, well under budget. The fix is to
  force a copy (e.g. `np.array(X[r], dtype=np.float32, copy=True)`) before the timer starts. That is a frozen-code
  change in eval/ and is pending the human. Until then, read a us_per_row above about 60 on a known ~45 us/row graph
  as suspect, and rescore before acting on it.
- Bookkeeping consequence: because of constraints_ok=false, select_next.py gives rev-xo-s0/s1 FAIL_REWARD (-1). Their
  records carry strategy_arm "conservative", so they count as conservative-arm dispatches. The same applies to
  rev-gm1-s0/s1, which count at their gain_norm vs the mse parents. The verification runs therefore distort the
  conservative arm's UCB statistics. The orchestrator should relabel them strategy_arm "verification" (I did not,
  because that field is not the reviewer's).

## Recommendations
- Deploy/LB: this node is still the best single model, but plan with about 0.4368 search / 0.5569 masked (3-seed
  means), not 0.4388 / 0.5566. A seed average (s0/s1/s2 share solution.py and constants, so the front-end is
  shared) is not affordable now. Three GRU cores come to roughly 90-100 us/row, over the 68 us/row budget. Even a
  2-seed average needs the L-8 speed work first.
- Next mutation (config-only, from this node): attack the early peak. Either `weight_decay` > 0 or input dropout on
  the 112 innovations, or `epochs` 6 so that the OneCycle anneal ends near the observed peak. Kill line: judge on at
  least 2 seeds, because a gain sd of 0.0033 (L-9) makes one-seed comparisons of +0.003 changes uninterpretable.
- Speed: L-8's folded-constant numpy front-end (one compare plus reduceat for the bits) is now worth doing,
  because this node is the deployable best and costs 12 us/row more than cons-gm1-1.
- Next ablation: innovations vs the 3 bits (still untested, L-7). The bits are almost free; the 112 innovations
  carry most of the cost.
- Scorer: copy the row before timing (Timing note). Pending the human.
