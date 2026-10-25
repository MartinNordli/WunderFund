# Lessons (written by the reviewer; cite by id)

Format: `### L-<n>: <generalized rule>`, then run(s), isolated causal change, measured delta in units of
noise_std with CI, and scope/caveats. Merge or discard duplicates.

### L-1: Batched GPU prediction must run in strict fp32 (TF32 off for both cuda.matmul and cuDNN) to match the row-by-row ONNX CPU path; training may keep TF32
- Runs: baseline-gru-s0/-s1/-s2 (setup baseline). Evidence: eval/PARITY.md section 2 and the runs' score.json.
- Isolated causal change: src/train.py predict() disables torch.backends.cuda.matmul.allow_tf32 and
  torch.backends.cudnn.allow_tf32 during prediction (diff da17cfc..4a03938, the only src/ change). Weights unchanged.
- Measured: row-by-row parity max abs diff 1.2e-3 with TF32 (reported in PARITY.md; that run was not kept) vs
  8.1e-6 to 9.7e-6 with fp32 across the 3 seeds. 1.2e-3 is 60% of the 2e-3 tolerance and is likely to be larger for deeper
  or wider models (not measured). The search-score effect was not measured (no TF32 preds were scored), so there is no delta in
  noise_std units.
- Scope/caveats: applies to every family whose prediction uses GPU matmul/conv (GRU, attention, conv) over 20k-step
  sequences. Keep the toggle inside predict() (also used for val/best-epoch scoring). Use try/finally so that an
  exception does not leave TF32 off for the rest of training. A parity diff near 1e-3 on a new run first suggests a
  precision mismatch, not a causality bug.

### L-2: Decode any distributional head with the metric-optimal f* = E[|y_c| y_c | x] / E[|y_c| | x], not E_P[y]
- Run: spec-sig1-1 (lattice categorical head on the 2x128 GRU). Isolated causal change: decode only; the weights
  are identical, and E_P[y_c] is swapped for the |y_c|-weighted conditional mean (theory: insights I-1).
- Measured: internal val WP (256 fold-0 train seqs) 0.4137 (f*) vs 0.3931 (E_P), +0.021. That is about 18 noise_std
  if read on the search scale, but it is internal val with no CI and not a scorer number. preds/search_ep.npy
  exists but is unscored.
- Scope/caveats: one model and one seed. It applies to any head that outputs a distribution (categorical, mixture,
  quantiles). f* is a convex combination of clipped values, so it is bounded in [-2, 2] and needs only a tiny
  denominator guard. Zero-mass classes (k = 0) drop out of f*, as I-1 predicts.

### L-3: A per-group categorical (tick-lattice) CE head does not beat MSE regression on the GRU trunk at matched budget; it redistributes skill across unit groups, so always read per-unit scores next to the global WP
- Run: spec-sig1-1 vs baseline-gru-v2-s2 (current best). Isolated causal change: head + loss + decode (MSE
  regression -> 4-way group head + per-target k categoricals with plain CE, f* decode). Trunk, schedule, 8 epochs
  and seed are unchanged.
- Measured:
  - search all-rows +0.0029 = 2.69 noise_std, paired chain-bootstrap 95% CI [-0.0045, +0.0098], not significant;
    masked +0.0024.
  - Per unit: 0.125 -0.006, 0.241 -0.009, 0.469 -0.0245, 0.657 +0.011. Against the 3-seed sd of each unit's score
    (0.0002 / 0.0017 / 0.0020 / 0.0018), these are -25 / -5 / -12 / +7 sd.
  - The global score rose while within-group skill fell in 3 of 4 groups. The most likely gain is between-group
    calibration (one-hot P(g) puts each group on its own tick scale) plus the 0.657 group.
- Scope/caveats:
  - One seed, 8-epoch OneCycle. The lattice starts slower (epoch-1 val 0.28 vs 0.37), so a longer matched
    schedule is untested.
  - The joint (s, delta) lattice (sig-1's parity argument) was not tested; only per-target marginals were.
  - Cost: 268 head outputs + softmaxes + decode added 11.6 us/row (32.5 -> 44.1), not the +2 us the idea
    estimated. Budget about 0.04 us per head output for 1-thread ONNX.
  - A follow-up that wants the 0.657-group gain should keep the MSE trunk/head for the other groups (e.g. a
    regulariser or per-group mixture) rather than replace it.

### L-4: On split_v2 a paired search diff has bootstrap sd of about 0.0035, about 3x seed noise_std (0.00114); gain_norm > 2 is not evidence, and a 2-model diff needs about +0.007 to be significant
- Run: spec-sig1-1 vs baseline-gru-v2-s2: gain_norm 2.69 (> 2x noise) with CI [-0.0045, +0.0098] (sd 0.0035,
  2000 chain-level resamples), significant=false.
- Isolated causal change: none (evaluation property). The sequence/chain resampling captures sampling noise over
  1070 search seqs, which seed noise_std does not.
- Scope/caveats:
  - The sd is measured for one pair of similar GRU models. For more correlated pairs (e.g. small tweaks of the
    same model) the paired sd will be smaller; for very different models it may be larger.
  - Consequence for idea design: kill criteria with a +0.005 gain threshold sit below the detectable effect. Set
    them at >= 2x the expected paired sd, or plan multi-seed runs.
  - Per-unit scores on the small groups (101-114 seqs) are noisier still and have no CI from the scorer.
  - More data points (2026-10-25): cons-gm1-1 and cons-gm1-2 vs baseline-gru-v2-s2 (same trunk and seed, loss change
    only) both have paired sd 0.0029. So even a one-line loss change on the same seed decorrelates the search errors
    almost as much as a head swap. Budget about 0.003 paired sd for any retrained 2-model diff on split_v2.
  - Counter-example (2026-10-25): cons-sig4-1 vs baseline-gru-v2-s2 (same seed, input augmentation only, L-7) has paired
    sd 0.0017. That is half the loss-change value. So the 0.003 budget is conservative, but the sd ranges over 0.0017-0.0035
    and is not predictable from the size of the change.

### L-5: Train on the metric's row weights: |clip y|-weighted MSE (the f* = E[|y_c| y_c | x] / E[|y_c| | x] estimator) beats plain MSE by about +0.018 on the 2x128 GRU, and most of the gain survives the emulated mask
- Run: cons-gm1-1 vs baseline-gru-v2-s2 (current best before this run). Isolated causal change: config `loss`
  mse -> wmse only. src/ is byte-identical (diff 7dfb353..5e0f98e touches only runs/cons-gm1-1/config.json), and
  the seed, data order, schedule and best epoch (8) are the same.
- Measured:
  - search all-rows +0.0184 = 16.2 noise_std, paired chain-bootstrap CI [+0.0124, +0.0242] (6.3 paired sd),
    significant; masked (g_A emulation) +0.0168.
  - Internal val (256 fold-0 train seqs, independent of search) +0.0199 at epoch 8, and above the parent at every
    epoch (+0.012 at epoch 1).
  - Per unit (0.125/0.241/0.469/0.657): +0.004 / +0.013 / +0.001 / +0.028. The gain sits in the 0.657 group,
    which I-3 flags as over-dispersed and biased under the unweighted fit, and in the 0.241 group.
- Size check: I-1 predicted +0.014..0.016 from ridge/LightGBM. The GRU gains slightly more, which is plausible for
  a model that can also shift its sequence level. I-16 predicted the weighting gain shrinks under the mask. On ridge
  it kept 78% under g_A (0.0125 -> 0.0098); here it keeps 91%. That is consistent with g_A, and g_B was not scored.
- Scope/caveats:
  - One scored seed so far. Seed reruns rev-gm1-s0/-s1 (each paired with the same-seed mse parent) are trained
    and pending scoring. Their internal val repeats the gain: +0.0203 / +0.0204 vs mse s0 / s1.
  - Default for all regression heads from now on: compare new ideas against a wmse parent, not an mse one.
  - L-2 is the same principle for distributional heads. The lattice gain in L-3 (+0.0029 n.s. vs mse) is now
    below this wmse baseline.
  - Inference is unchanged (33.5 us/row, 0.68 MB), so the gain costs nothing.

### L-6: A pooled-batch weighted-Pearson auxiliary loss at lambda = 0.1 adds nothing measurable on top of wmse
- Run: cons-gm1-2 vs cons-gm1-1 (same seed, same trunk). Isolated causal change: + 0.1 * (1 - rho_w), with rho_w
  the |clip y|-weighted Pearson pooled over the masked rows of the 32-sequence minibatch (src/train.py
  pooled_wpearson, f7b3921).
- Measured:
  - search +0.0004 (0.43165 vs 0.43126) = 0.34 noise_std; masked +0.0003; internal val +0.0004 at epoch 8, with
    curves within 0.0015 at every epoch.
  - Per unit within +-0.0015. No paired CI between the two siblings was computed. Against parent s2 the two CIs
    are almost identical ([+0.0130, +0.0247] vs [+0.0124, +0.0242]).
- Why: the term is about 4% of the loss (0.1 * (1 - 0.45) against wmse about 1.4). Also, wmse already estimates
  the population optimum of the same metric (I-1), so the Pearson gradient mostly points where wmse already goes.
- Scope/caveats:
  - Only lambda = 0.1 was tested. lambda = 0.5 (idea gm-1's other arm) is untested, but it would have to beat the
    roughly 0.003 paired sd (L-4) to be detected.
  - Within noise, prefer wmse alone (no extra code, about 2% faster training).
  - pooled_wpearson is verified against the numpy metric (tests/test_pooled_wpearson.py) and can be reused.

### L-7: Give the GRU explicit causal first differences: pre-whitened AR(1) innovations of all 112 inputs plus 3 exact change bits add about +0.008, spread evenly across unit groups (raw-level GRU, 8 epochs)
- Run: cons-sig4-1 vs baseline-gru-v2-s2 (same seed 2, trunk, mse loss and schedule). Isolated causal change: GRU input
  112 -> 227 = [x | e | bits], e_j = clip((x_t - phi_j x_{t-1} - c_j) / sigma_j, +-5), with constants fitted on 512 train
  seqs (the internal val is excluded), and 3 bits (i0 price, i1 price and i0 trade group changed). Innovations and bits
  were not ablated separately.
- Measured:
  - search all-rows +0.0076 = 6.6 noise_std, paired chain CI [+0.0042, +0.0108] (paired sd 0.0017), significant.
  - Masked (g_A emulation) +0.0049, no CI.
  - Per unit (0.125/0.241/0.469/0.657): +0.010 / +0.011 / +0.010 / +0.009.
  - Internal val +0.011 at the best epoch, and above the parent at every epoch (+0.011 at epoch 1).
- Against the current best: cons-gm1-1 (wmse, 0.43126) is still 0.011 higher on search and 0.012 higher on masked.
  The innovation gain was measured on an mse parent. The wmse gain (L-5) sits in the 0.657 and 0.241 groups, while
  this gain is even across all four groups, so the two look complementary. Whether they add up is untested
  (crossover xo-gm1-sig4-1).
- Mechanism: the +-5 clip rarely binds. Over 32 train seqs on rows 99+, the clip fraction is 0.1% for i0 p, 1.1% for
  i1 p and 0.6% on i0 price-change rows (runs/cons-sig4-1/logs/review_check.json). So e works as a rescaled difference,
  not a saturated change flag. Event rates are 18% / 10% / 33%.
- Scope/caveats:
  - One seed. The masked gain is right at the idea's +0.005 kill line.
  - Cost: +13 us/row (32.5 -> 45.8). The projected 1803 s is still under the 2700 s budget.
  - The a2/a3 deconvolved driver adds nothing: its unsmoothed form is a linear function of x and e (precheck
    incremental R^2 <= 0.0004 on |t|, 0 on the signed residual). Do not revisit it without a new argument.

### L-8: In the 1-thread row loop, cost scales with the number of ops, not FLOPs: each ORT node or numpy call costs about 1 us. Keep per-row feature engineering out of the ONNX graph and fuse numpy ops
- Run: cons-sig4-1 export variants (runs/cons-sig4-1/logs/stdout.log, the ORT profile and selfcheck lines).
  - Front-end inside ONNX (13 elementwise nodes): 55.7 us/row. Lean single-row graph (27 nodes): 51.7 us/row.
  - numpy front-end + core-only ONNX: 45.6 us/row. The parent is 33.2 in the same session.
  - In the profile every elementwise node (Equal, Mul, Sub, Clip, Min, Concat, Cast, Not) costs about the same, with
    the 112-wide vectors. That is about 1.3 us per node unprofiled ((51.7 - 33.2) / ~14).
- Isolated causal change: placement of the same arithmetic (ONNX vs numpy). Model and preds are identical, parity 5e-6.
- Scope/caveats:
  - The numpy front-end is also not free: about 10 us for ~15 calls. A cheaper path folds the constants
    (e = clip(x*a - prev*b - d)) and uses one compare + np.logical_or.reduceat for the bits.
  - The parent's torch-exported GRU core already carries Transpose/Squeeze/Reshape nodes (6 in the profile), which
    are a cheap speed target. Untested.
  - Complements L-3: there is a fixed cost per op (this lesson) plus about 0.04 us per head output (L-3).
