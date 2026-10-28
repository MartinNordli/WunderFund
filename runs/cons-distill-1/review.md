# Review: cons-distill-1 (distill-ens3: 3-seed gru_innov ensemble distilled into one 2x128 student, conservative)

Reviewer verdict: **accept_with_caveat**. The audit is clean, but the result is null and the kill criterion is met.
- Search 0.43873 vs parent cons-ep6-1 0.43874: -0.00001 = -0.01 noise_std. Paired chain CI [-0.0009, +0.0009],
  sd 0.00046, not significant. The kill line was +0.002.
- vs the current best xo-gm1-sig4-1 (0.43883): -0.0001 = -0.09 noise_std. Masked 0.5570 vs 0.5566 (+0.0004).
- The ensemble's own gain over the parent on search is +0.0037. The CI upper bound (+0.0009) caps the share the
  student captured at <= 24%. The point estimate is 0%.

Caveats:
1. The teacher is in-sample on the student's training rows. About half of the teacher's advantage there is
   memorised label (see the in-sample check below).
2. The internal-val gain (+0.0017) is not evidence. It is noisy (seq-bootstrap sd 0.00096; chain-level is likely
   about 2x). It is also mildly optimistic, because all three teachers' checkpoints were chosen as the best epoch
   on these same 256 val seqs.
3. One seed.

Lesson: L-15 (new). L-4 updated with a new paired-sd data point, and L-11 with a pointer. Also cited: L-9, L-13.

Parent: cons-ep6-1 (6a73f0a; gru_innov 2x128, 227 inputs, wmse, 6 epochs, seed 2). Run: d68a071 on exp/cons-distill-1
(base acdd9be = speed-1 fast export). wt/cons-distill-1 HEAD = git_ref, and src/ is clean.

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | **Pass.** Config = parent + `distill: {teacher: runs/cons-distill-1/teacher_train.npy, alpha: 0.5, teacher_runs: [xo-gm1-sig4-1, rev-xo-s0, rev-xo-s1]}`. The diff acdd9be..d68a071 touches src/distill.py (new), src/main.py (`teacher` stage), src/train.py (loss_fn + loader, 20 lines) and tests/test_distill.py. Target = 0.5\*clip(y) + 0.5\*clip(teacher), with weights \|clip(true y)\| x mask x finite(y). This is the stated hypothesis. |
| Training identical to the parent otherwise | **Pass.** Between 6a73f0a and acdd9be (speed-1), only training-neutral changes reach training: a NaN guard in loss_fn (train y has no NaN), fit_ar1 also returns idx, and full_labels/export paths that are not used here. Same seed, same batch order, same AR(1) constants (512 train seqs), same internal val. A CPU re-prediction of both checkpoints on internal val reproduces train_meta exactly (0.43598 / 0.43765). |
| Teacher stage | **Pass.** Teachers are loaded from their own runs' ckpt + config, and each is checked against its stored preds/search.npy (max abs diff 0.0 for all three). The search X is read for this check only: no labels, nothing fitted. The teacher predicts the 9537 TRAIN seqs through the same causal batched fp32 path (unidirectional GRU, no look-ahead). The mean is stored as float16 in train_ids order. |
| Label use | **Pass.** Train labels are used only for the student loss and its weights. The teachers saw only train minus the internal val (train_seqs 9281 each). Internal val (first 256 fold-0 seqs) is held out of the teachers and of the student. **Caveat:** the teachers' best epochs (5/5/6 of 8) were selected on that internal val. This is a few bits of val selection that the student inherits through its target. It is not a leak into search/vault, but it makes internal val mildly optimistic for distilled students. |
| Future info / sequence identity | **Pass.** The model and front-end are unchanged from the parent. There are no seq_ix features. The teacher target is a training label, not an input, and does not appear in inference. |
| Fitting outside train | **Pass.** No scaler, PCA or pseudo-label is fitted on search/vault. |
| Label paths | **Pass.** `git diff acdd9be d68a071` and the logs have no references to SECURE_DIR, splits, search_y, vault_y, WF_LABELS or full_labels. eval/run_solution.py was used only for the standard self-check on search X. |
| Scorer / constraints | **Pass.** score.json is present: constraints_ok true, parity 1.0e-5 (self-check 1.9e-5), 31.8 us/row (1,755 s projected), 0.84 MB, peak 142 MB, deterministic=true. submission/solution.py is byte-identical to src/solution_innov_fast.py (the speed-1 lean path), and the ONNX graph is exported from the scored checkpoint. |
| Significance | gain_norm -0.01, CI [-0.0009, +0.0009], significant=false. **Killed** (< +0.002). |

## Reviewer checks (runs/cons-distill-1/logs/review_check.py, review_check2.py -> review_check.json; CPU, no GPU)
Search was checked label-free (prediction files only). Internal val and in-sample checks use train labels only.

| Quantity | Search | Internal val (256) |
|---|---|---|
| Teacher (ensemble) - parent | +0.0037 (scorer) | +0.0055 (seq sd 0.0013) |
| Student - parent | -0.0000 [-0.0009, +0.0009] chain | +0.0017, seq-boot [-0.0001, +0.0036], sd 0.00096 |
| beta of the student's shift on (ens - parent) | 0.36 (corr 0.54) | 0.36 (corr 0.54) |
| rms(student - parent) / rms(ens - parent) / rms(student - ens) | 0.063 / 0.094 / 0.080 | - |

In-sample wp on 256 train seqs that every model trained on (the same seqs as build_teacher's in-sample check):

| Model | In-sample | Internal val | Excess |
|---|---|---|---|
| parent | 0.4441 | 0.4360 | +0.0081 |
| student | 0.4457 | 0.4376 | +0.0081 |
| teacher | 0.4545 | 0.4415 | +0.0130 |
| xo-gm1-sig4-1 | 0.4479 | 0.4358 | +0.0122 |

Teacher minus parent is +0.0104 on the training rows vs +0.0055 held out. So roughly half of what the soft target adds
on the student's training rows is the 8-epoch teachers' memorised fit to those rows' labels, not transferable skill.
The two sets are different seqs, so the cross-set excess also includes a set-difficulty term. The within-set
model differences are the robust numbers.

Reading:
- The student moved 36% of the way toward the ensemble, the same fraction on both sets. On search that movement
  bought nothing. The rest of its shift (rms 0.053, orthogonal to ens - parent) is new seed-like variation, so the
  student is only 15% closer to the ensemble than the parent (27% in squared distance).
- The internal-val +0.0017 and the search 0.0000 differ by 1.6 combined sd (more if chain-level). Inverse-variance
  pooling gives +0.0003 +- 0.0004. The internal-val number is noise plus a small val-selection tilt, not a hidden
  search loss.

Note: the two review checks appended their output to logs/stdout.log through bin/launch.
