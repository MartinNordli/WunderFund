# pp-d8-1: epoch-reset causal output smoothing (idea d-8)

Parent: cons-level-1 (gru_innov 2x128 + level loss, seed 2, 6 epochs), code ae2e444, checkpoint reused, no retraining.
Commit a4fd3f7 (branch exp/pp-d8-1). Arm conservative, operator mutation. CPU only (gpu none).

## What changed
- `src/smooth.py` (new): the event/age computation, the causal EMA, the WP metric (eval/metric.py formula, all rows
  >= 99 with finite y), the grid fit, the cross-fit and profile, and the apply/package CLI (`valpred | fit | apply`).
  Rule per target k: q = p on the first predicted row (step 99) and on every row where the i0 price columns 0:22
  changed (= the front-end's event bit 0, `self.rb[0]`) or at sequence start. Otherwise
  q = beta[b,k] * q_prev + (1 - beta[b,k]) * p with b = 0/1/2 for 1-9 / 10-99 / >=100 steps since the last change.
  The EMA starts at step 99 because the stored preds have warm-up rows 0. The age counter runs from step 0.
- `src/solution_innov_fast_smooth.py` (new, copied to submission/solution.py): the parent's fast solution plus about
  15 lines (an age counter and a 2-float EMA, constants in `smooth.json`). model.onnx and input_constants.json are
  byte copies of the parent's.
- `tests/test_smooth.py`: the vectorised event_age + smooth agree bit-for-bit with a naive row-by-row reference
  (the solution.py logic), and beta = 0 is the identity. Passed.

## Fitting data
I did not reuse runs/anomaly/val_preds_12.npy, because it does not contain cons-level-1 (its 12 models end at
cons-ep6-1/-2). Instead I predicted cons-level-1 on its 256 internal-val train sequences (first 256 of fold 0) on CPU
from runs/cons-level-1/ckpt/model.pt (34 s, 4 threads). Spot parity vs the stored GPU vault preds (vault seq 0) was
5.8e-6. Base internal-val WP = 0.43810, which equals the parent's logged epoch-6 val_wp. The cached preds are in
runs/pp-d8-1/cache/val_preds.npy.

## Results (internal val, train labels only)
2-fold cross-fit (random halves of the 256, seed 0), coordinate descent on the grid
{0, .1, ..., .9, .95, .98} per bucket:

| variant | fold fit on half A | fold fit on half B | cross-fitted gain |
|---|---|---|---|
| shared (3 betas) | all 0 | all 0 | 0.0 |
| per target (6 betas) | all 0 | b2/t0 = 0.1, else 0 (held-out -3e-7) | -9e-8 |

On all 256 the full fit gives shared = all 0 (used for the deliverable) and per target = b2/t0 0.1 (+2e-7 in-sample, noise).

1-D profile (one bucket smoothed at a time, betas shared over targets; gain in mean WP on all 256; both halves and
both targets have the same sign everywhere, except the b2 entries at beta <= 0.1, which are within +-1e-5 with
mixed signs):

| beta | b0 (1-9) | b1 (10-99) | b2 (>=100) | all buckets |
|---|---|---|---|---|
| 0.02 | -0.000009 | -0.000013 | +0.000000 | -0.000022 |
| 0.05 | -0.000028 | -0.000039 | +0.000000 (t0 +2e-6, t1 -2e-6) | -0.000067 |
| 0.1 | -0.000069 | -0.000100 | -0.000004 | -0.000173 |
| 0.2 | -0.000196 | -0.000293 | -0.000024 | -0.000511 |
| 0.3 | -0.000390 | -0.000596 | -0.000062 | -0.001045 |
| 0.5 | -0.001059 | -0.001689 | -0.000219 | -0.002974 |
| 0.7 | -0.002441 | -0.004195 | -0.000611 | -0.007355 |
| 0.9 | -0.006048 | -0.013093 | -0.002192 | -0.022679 |

Within-bucket WP change at beta 0.5: b0 -0.0042, b1 -0.0041, b2 -0.0012. Bucket |y|-weight shares on val:
event rows 17.4%, age 1-9 24.0%, 10-99 38.3%, >=100 20.4%. Base within-bucket WP: 0.510 / 0.472 / 0.427 / 0.369.
Full numbers are in runs/pp-d8-1/smooth_fit.json and logs/fit_smooth.log.

The loss grows monotonically with beta in every bucket, including the quiet >=100 bucket that the idea targeted
(flat to about 0.05, then negative). So the GRU's within-epoch output moves are information, not seed noise that an
own-output average can remove. The likely source is the non-price inputs that keep arriving inside an i0 price epoch
(volumes, trades, i1, a-features), which makes the newest prediction the best one. Averaging with older,
less-informed outputs only adds lag. The kill criterion is met: the cross-fitted gain is 0 on all rows. I can't
compute a masked score here, but no beta > 0 helps in any bucket.

## Deliverables
- preds/search.npy (1070, 20000, 2), preds/vault.npy (1873, 20000, 2): the fitted (all-zero) betas applied causally
  to the parent's stored preds. They are bit-identical to runs/cons-level-1/preds (np.array_equal True). Scoring
  would only reproduce the parent's score.
- submission/: the parent's model.onnx + input_constants.json, the new solution.py and smooth.json (betas 0).
- EMA code-path parity: runs/pp-d8-1/probe_sub is the same submission with large test betas
  [[.3,.5],[.8,.6],[.95,.9]], run row by row on search seqs 0-1 (eval/run_solution.py, infer image). Against
  offline smooth() of the parent's stored GPU preds the max abs diff is 1.8e-5, within the 2e-3 tolerance. The
  parent's raw parity is 8.5e-6, and EMA accumulation at beta 0.95 explains the extra.

## Runtime
- No training. CPU: val predict 34 s, beta fit + cross-fit + profile about 25 min in total, including two reruns
  after shape bugs in the reporting code. Apply took 30 s.
- Self-check (infer image, search seq 0, determinism on): 78.1 us/row, deterministic, no errors, peak RSS 109 MB.
  This node is a shared, loaded Xeon 6248R. The parent's submission timed on the same node right after gave
  79.7 us/row (its own record is 30.7 us/row on the scorer), so the smoothing overhead is below timing noise.
  The absolute us/row here does not represent the scorer node.

## Surprises
- The age 1-9 bucket loses at any beta, and so does the 10-99 bucket, which is the largest and loses the most.
  The idea's premise that within-epoch output movement is mostly model-specific noise does not hold for this GRU.
