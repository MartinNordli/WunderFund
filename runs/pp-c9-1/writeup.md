# pp-c9-1: post-hoc 2-parameter output map (idea c-9)

Parent: cons-level-1 (no retraining; its checkpoint, stored preds and model.onnx are reused). Worktree base ae2e444,
commit 4e60d21. Arm: conservative. Operator: mutation. CPU only (gpu none).

## What changed and why
- Map: c = (p0+p1)/2, d = (p0-p1)/2, p0' = s*tanh((c + b d)/s), p1' = s*tanh((c - b d)/s), with b and s shared
  across targets. This is the same as p' = s*tanh(M p) with M = [[1+b, 1-b], [1-b, 1+b]]/(2s). The motivation
  was I-16 (over-confident extremes off-distribution) and I-8 (the 1:1 c/d mix was verified on all rows only).
- `src/postmap.py` (new) has the stages valpred | fit | apply | export.
  - valpred: CPU prediction (4 torch threads) of the parent checkpoint on its 256 internal-val train sequences
    (the first 256 of fold 0, the same as `split_indices`). It took 112 s. The base all-rows WP is 0.438105,
    which matches the parent's logged epoch-6 val_wp of 0.43810, so CPU and GPU agree.
  - fit: a grid over b in 0.70..1.30 (step 0.025) and s/rms(pred) in geomspace(0.5, 16, 21) plus inf
    (rms = 0.695), 550 points. I store per-sequence sufficient statistics for every grid point, so the fold
    fits are exact argmaxes over subsets. The objective is the all-rows |y|-weighted Pearson, mean over t0/t1
    (eval/metric.py convention, tested against `metric.weighted_pearson`). The g_A soft-mask weight
    (runs/anomaly/mask_g_trainval.npy, column A) is computed only as a check and never enters the objective.
    I used 2-fold cross-fitting over contiguous halves in train index order (128/128 sequences).
  - apply: the map with (b, s) fitted on all 256 sequences, applied to the parent's stored search and vault
    preds. Warm-up rows stay 0.
  - export: the parent's model.onnx is copied unchanged. input_constants.json gets `"postmap": {"b", "s"}`.
- `src/solution_innov_fast.py`: an optional post-head map (np.dot 2x2, tanh, multiply) that runs only when
  `postmap` is present. Without it the behaviour is the same as before.
- `tests/test_postmap.py`: identity at (1, inf), the closed form, and the statistics against eval/metric.py.
  It passes.

## Fit results (internal val, train labels; full numbers in postmap_fit.json)
| | b | s (s/rms) | gain |
|---|---|---|---|
| full fit (256 seqs, in-sample) | 0.975 | 7.86 (11.3) | +0.00003 (seq SE 0.00006) |
| fold 0 fit (fit on half 1) | 1.000 | inf | held-out on half 0: 0.00000 |
| fold 1 fit (fit on half 0) | 0.950 | 3.93 (5.66) | held-out on half 1: -0.00025 (g_A -0.00038) |
| cross-fitted, pooled 256 seqs, all rows | | | -0.00018 (seq SE 0.00021, 95% CI [-0.00059, +0.00022]) |
| cross-fitted, g_A soft-mask CHECK | | | -0.00039 (seq SE 0.00025, CI [-0.00091, +0.00008]) |
| full fit under g_A, in-sample CHECK | | | -0.00005 |

The SEs are sequence-level. The chain SE would be larger (about 2.2x on search).

Per unit group, cross-fitted gain (all rows / g_A): 0.12543 (25 seqs) +0.00037 / +0.00059; 0.24133 (32)
+0.00005 / -0.00073; 0.46854 (82) -0.00025 / -0.00008; 0.65687 (117) -0.00070 / -0.00085.

Surface shape (full data):
- s: any real compression hurts. At b = 1, s = 4 rms gives -0.00012, s = 2 rms -0.0021 and s = 1 rms -0.0136.
  The tanh family only helps in the near-linear limit (s >= 6.7 rms, at most +0.000014).
- b: the optimum is at 0.975-1.0. Going 0.05 away from 1 costs about 0.0002 and 0.1 away costs about 0.0006.
  The 1:1 c/d mix is confirmed on train internal val, too.
- The g_A-weighted argmax (check only, not used) is b = 1.025, s = 5.66 rms, gain +0.00014. That is far from the
  +0.001 hypothesis.

Against the brief's kill criteria: the cross-fitted gain is below +0.0008 (all rows and the g_A proxy both
negative). b is stable between folds (0.05 apart), but s is not (inf vs 5.66 rms). The fitted map is a near
identity: on the search preds the maximum |p' - p| is 0.064, with a slight 2.5% shrink of d. My reading is that the I-16 gain
(x1.5 + hard clip, i.e. a hard clip at about 1.33) does not carry over to a smooth tanh compression. tanh also
shrinks moderate predictions, and on these train rows that costs more than the tail gains. The I-16 effect
was measured on masked vault, not train rows, so a hard clip might still behave differently there.

## Runtime
- No training. CPU: valpred 112 s and fit 357 s (CPU, 4 threads at most). Apply and export took 2 s.
- Self-check (infer image, search seq 0, determinism on): deterministic, no errors, peak RSS 109 MB,
  81.3 us/row. This node is the shared Xeon 6248R (load average about 16), not the 8470. On the same node and the same
  sequence, the parent's unchanged submission measures 75.7 us/row (its official measurement is 30.7 us/row).
  The map therefore adds about 6 us/row here (about 7%), which projects to about 2-3 us/row on the reference node.
- Parity (row-by-row ONNX + map vs the stored, mapped batched preds, search seq 0): max abs diff 1.9e-5.
- Artifact: the parent's model.onnx (0.95 MB) + input_constants.json + solution.py.

## Surprises / notes
- The prediction rms is 0.695, so the q99.9 of |p| is 1.72. A tanh that bites on the tails also moves
  moderate predictions a lot.
- preds/val_internal.npy (the parent's train internal-val predictions, 41 MB) and logs/grid_stats.npz are kept for reuse.
