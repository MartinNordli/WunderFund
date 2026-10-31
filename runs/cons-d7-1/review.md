# Review: cons-d7-1 (idea d-7, Rao-Blackwellised targets from a cross-fitted hindsight teacher)

- Reviewer: reviewer agent, 2026-10-31. The audit was triggered by the surprise rule (move -0.0453 > 0.010).
- Parent: cons-level-1 (ae2e444). Code: exp/cons-d7-1 @ 12ec047. The worktree is clean at that commit.
- **Verdict: accept_with_caveat.** The run is valid and the negative result is real, not a bug. The caveat is
  that the scorer's constraints_ok=false on runtime is a node artefact, not a property of the graph (item 4).
- **Lesson: L-21.**

## 1. Idea match: yes
The diff matches the d-7 recipe:
- Teacher: a 4-output gru_innov (T head wmse, D head MSE on |clip y|) trained on labels delayed by h=200. Its
  gradients start at row 99+h, and its output at r+h is written to label row r.
- Cross-fitting: chain-disjoint fold halves [1,2] / [0,3,4], asserted with split_v2 train_chain.
- Raw rows: rows < 99, rows > 19799 and NaN-label rows keep the raw recipe.
- Student: loss `soft` = sum D^ (pred - T^)^2 / sum D^, plus the level term with D^ weights. It runs at seed 2 for
  6 epochs with the final checkpoint.
- Isolation from the parent: the student config has no top-level `delay` or `n_out`. Internal val is scored on
  raw y. `input_constants.json` is byte-identical to the parent's, which shows the same training index set and
  seed. The only difference in the student is its target.
- Failed launches before the real runs, both fixed and committed:
  - the probe's halves-unpacking ValueError;
  - a too-strict val-chain assertion on teacher 1.
  - Both failures happened before any write. The probe wrote to its own `probe_targets.npy`.

## 2. Leakage: none found
- Inference graph: the same causal ONNX graph as the parent's (`review/graph_check.json`): 4 nodes, the same
  ops, I/O, initializer shapes and opset. Only the weight values differ. solution.py and input_constants.json
  are byte-identical to the parent's.
- Future information: future train features (x up to r+200) and train labels are used only as training targets.
  That is allowed, and the idea's feasibility note says so.
- Fitting: no teacher predicts its own training sequences or chains. Internal val (256 fold-0 seqs) is not in
  the student's training set (`review/align_check.json`: val_in_student_train=false).
- No seq_ix or sequence identity is used as a feature.

## 3. Label access: clean
- The diff scan finds no search_y, vault_y, SECURE_DIR, eval/ or search/vault loading.
- One reference to `data/splits/split_v2.json`: `src/distill.py: train_chains()` reads only the `train_chain`
  field. Those are feature-derived chain ids of train seqs, used only in disjointness assertions. They are not
  fitted on and are not label information. This is benign. A later cleanup could move the field into
  data/dev/meta.
- `full_labels` appears only in unchanged parent context.

## 4. Scorer and constraints
- score.json is present. parity_max_abs_diff is 6.3e-6 (tolerance 2e-3). The scorer reports determinism ok,
  0.84 MB and peak 142 MB.
- constraints_ok=false: the scorer measured 72.8 us/row and projected 4017 s.
  - This is the slow-node artefact. On the same node at the same time the parent's graph measured 73.8 us/row
    (`logs/selfcheck_parent_same_node.json`). On the old scorer node the parent measured 30.7 us/row and passed.
  - The graph is structurally identical to the parent's (item 2), so platform runtime is inherited.
  - Not a real constraint failure. Moot anyway, because the run is far below its parent.
- I recomputed the student's internal-val preds on CPU from ckpt/model.pt. They reproduce the implementer's
  WP(y, student) = 0.40395, so the checkpoint matches.

## 5. Significance
- search 0.39450 vs 0.43978: -0.0453 = -39.7 noise_std. Paired chain CI [-0.0513, -0.0395]. Significantly
  worse.
- Masked 0.5255 vs 0.5580 (-0.0325).
- Per unit 0.125 / 0.241 / 0.469 / 0.657: -0.051 / -0.060 / -0.061 / -0.052.
- The loss is uniform. The targeted 0.657 group shows no gain (the hypothesis predicted >= +0.004 there).
- The kill criterion is met.

## 6. Is the drop a bug? No. Numeric alignment spot-check (`review/align_check.json`, train labels only)
- Sample: 24 seqs from each teacher's held-out half. Statistic: WP(y[r], T^[r+k]) on rows 299..19599.

  | k | -200 | -50 | -10 | -1 | 0 | +1 | +10 | +50 | +200 |
  |---|---|---|---|---|---|---|---|---|---|
  | teacher-0 half, t0 | 0.16 | 0.68 | 0.811 | 0.8174 | 0.8176 | 0.8178 | 0.815 | 0.72 | 0.34 |
  | teacher-1 half, t0 | 0.04 | 0.64 | 0.855 | 0.8663 | 0.8666 | 0.8668 | 0.862 | 0.72 | 0.24 |

  (t1 has the same shape.)
- The peak is at k = 0..+1. The values there are flat to 2e-4, as expected for a label that is constant on
  price epochs. An off-by-one would cost at most about 2e-4 of target quality, so there is no meaningful
  misalignment. The unit test also checks the read-out mapping exactly.
- Sequence order: rolling T^ by one sequence gives WP -0.04 to +0.004. There is no sequence mix-up, and both
  halves were written into the right rows.
- Rows < 99 and >= 19800 equal clip(y) and |clip(y)|. 99.7-99.9% of the middle rows are replaced; the rest are
  ties at the +-2 clip. No T^ is NaN where y is finite. D^ >= 0, with mean 0.68 / 0.72.
- Targets shape (9537, 20000, 4) matches train_y. The fold values are {0..4}. Every student training sequence
  has exactly one held-out teacher (5722 + 3815 = 9537).

## 7. Is the implementer's diagnosis supported? Yes, and it is sharper than stated
Checked in `review/align_check.json` and `review/mechanism_check.json`, on internal val held out from teacher 0,
with |y| weights:
- Teacher bias. A wmse-optimal T^ = E_w[y | x_{<=r+200}] would leave y - T^ |y|-orthogonal to every causal
  prediction. It is not orthogonal:
  - the slope of (y - T^) on the parent is 0.142 (t0) / 0.106 (t1);
  - T^ keeps only 86% / 89% of y's slope on the parent.
  - The teacher under-uses causal information.
- Student inherits it. Write the student as S = 0.80 P + S_perp:
  - S_perp is 24% of the student's |y|-weighted variance;
  - corr(S_perp, T^ - y) = +0.21 / +0.22, while corr(S_perp, y) = +0.02.
  - 0.872 x 0.449 + 0.489 x 0.025 = 0.404 reproduces WP(y, S) exactly.
  - So the whole deficit is dilution by teacher error that is predictable from x_{<=r}. Most of that error lies
    outside the parent direction, which is why the parent-residual corr (0.12) understates it.
- Under the student's own D^ weights, the residual's slope on the parent is about 0 (0.003 / -0.033). The student
  therefore sees no corrective signal along the parent direction, and it never sees y.
- The premise's "several times" variance reduction was in fact 30% residual variance. Even that does not matter:
  label noise is not the bottleneck on this trunk (L-15).

## Follow-ups
- Do not fund variants that drop y from the loss (L-21).
- A parent + residual-teacher variant needs to pass the L-21 bias gate on held-out train rows before any GPU
  time.
- Cleanup, not done by the reviewer: `cache/cons-d7-1/targets.npy` (3.05 GB) and `runs/cons-d7-1/ckpt/teacher*.pt`
  can be deleted. They are regenerable.
