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
  - More data points (2026-10-28):
    - con-sig3-1 vs cons-gm1-2 has paired sd 0.0006, the lowest so far. The change was training augmentation
      only, with the same seed and the same epoch-1 batch order.
    - agg-hft2-1 vs xo-gm1-sig4-1 has paired sd 0.0016 (+13 input features).
    - So the paired sd of a same-seed change ranges over 0.0006-0.0035.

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
  - Seed reruns (scored): rev-gm1-s0 +0.0207 [+0.0150, +0.0262] and rev-gm1-s1 +0.0174 [+0.0116, +0.0229], each
    vs the same-seed mse parent. With s2 the 3-seed mean is +0.0188, seed sd 0.0017. Internal val repeats it:
    +0.0203 / +0.0204.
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
  this gain is even across all four groups, so the two look complementary. Update (2026-10-28): they add up, and on
  a wmse trunk the innovation gain is +0.0062 as a 3-seed mean (L-9).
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
  - Event-gated front-ends cost about 2x more on vault than on search, because vault's book is more active.
    agg-hft2-1's decoder and engine run only on i0/i1 price-change rows and cost +5.7 us/row on search vs +10.5 on
    vault (warm A/B vs the parent). Time any event-gated code on vault rows, not only on the scorer's search rows.

### L-9: The wmse loss gain (L-5) and the innovation-input gain (L-7) add up with no measurable interaction, but the innovation gain on a wmse trunk is +0.006 on average with a seed sd of 0.003, so the one-seed +0.0076 was an upper draw
- Runs: xo-gm1-sig4-1 (seed 2) vs cons-gm1-1 and cons-sig4-1, the two single-change parents. Seed reruns
  rev-xo-s0 vs rev-gm1-s0 and rev-xo-s1 vs rev-gm1-s1. Isolated causal change in each pair: GRU input 112 -> 227
  (AR(1) innovations + 3 event bits, model gru_innov at 6a73f0a) on an unchanged wmse 2x128 GRU, same seed and schedule.
- Measured:
  - Additivity at seed 2 (common base baseline-gru-v2-s2): wmse alone +0.0185, innovations alone +0.0075, both
    +0.0261. The interaction is +0.0000 all-rows and -0.0007 masked.
  - Innovation gain on wmse, paired chain CI per seed: s0 +0.0025 [-0.0017, +0.0065] n.s.; s1 +0.0086
    [+0.0054, +0.0115]; s2 +0.0076 [+0.0041, +0.0111]. The 3-seed mean is **+0.0062 = 5.4 noise_std**, with seed
    sd 0.0033 and SE 0.0019. Masked: +0.0033 / +0.0068 / +0.0042, mean +0.0048, no CI.
  - All 12 per-unit deltas (4 groups x 3 seeds) are positive. Internal val gains +0.0080 / +0.0105 / +0.0097 rank the
    seeds as search does, so the weak seed 0 is a weaker model, not search noise.
  - 3-seed stack over the mse baseline: +0.0251 (0.43679 vs 0.41167). The single gains sum to +0.0264 (3-seed wmse
    +0.0188, 1-seed innovations-on-mse +0.0076), so the cross-seed interaction is about -0.001, inside the noise.
  - Overfitting: with innovations the internal val peaks at epoch 5 / 6 / 5 and then falls 0.0013-0.0026 by epoch 8
    while the train loss keeps falling. The wmse raw-GRU parents peak at 8 / 6 / 8 and fall by at most 0.0003.
- Rules:
  - Input-side and loss-side changes on this trunk can be planned as additive. Measure a new input change against the
    current wmse parent, not the mse one.
  - The seed sd of a 2-model gain here (0.0033) is about 2x the paired bootstrap sd (0.0016-0.0021, L-4). The bootstrap
    CI covers search-sampling noise but not seed noise, so one-seed "significant" gains of under ~+0.008 can shrink by a
    third or more. Use at least 2 seeds before treating a gain of that size as its true size.
  - The best of n seeds is optimistic: xo-gm1-sig4-1 (0.4388) sits about 0.002 above the 3-seed mean (0.4368).
- Scope/caveats:
  - Only one mse + innovation model exists (seed 2), so additivity is exact only at seed 2.
  - The 227-input model's seed sd of the search score (0.0027) is higher than the wmse raw GRU's (0.0011), but this
    rests on 3 points each.
  - The early peak suggests 8 epochs at lr 1e-3 overfits once innovations are added. The sig-2 event pathway also
    peaks at epoch 5 (L-10). A regulariser or schedule change (weight_decay, dropout on e, epochs 6) is the next test.
    Update (2026-10-28): 6 epochs matches the 8-epoch best checkpoint within noise and trains 23% faster (L-13). So the
    early peak costs training time, not score.
  - The rerun runtimes (about 70 us/row, constraints_ok=false) are a scorer timing artefact, from lazy memmap page
    reads inside the timed loop (runs/xo-gm1-sig4-1/review.md, Timing note). The model costs about 45-47 us/row.

### L-10: Change information helps the 2x128 GRU when it arrives on every row (L-7/L-9), not as an event-clock summary held between events. A forward-filled slow event-GRU state adds nothing, and any second input pathway on this trunk peaks at epoch 5 under the 8-epoch schedule
- Run: agg-sig2-1 (idea sig-2) vs cons-gm1-1 (same seed 2, wmse, schedule). Isolated causal change: a 1x64 GRU
  updated only on i0 price-change rows, reading [x | 76-dim integrate-and-dump of the inter-event rows], with its
  state forward-filled into layer 1 of the unchanged 2x128 GRU (input 112 -> 176). Model gru_event at 54a5185.
- Measured:
  - search +0.0003 = 0.25 noise_std, paired chain CI [-0.0035, +0.0040], not significant; masked -0.0013.
  - Internal val -0.0008 (SE 0.0025). Top activity quintile -0.0006 and vault-activity-reweighted -0.0007, both
    on internal val. The kill is confirmed.
  - vs the current best xo-gm1-sig4-1 (per-row innovations, +13 us/row): -0.0073 search (-6.4 noise_std),
    -0.0055 masked, at a higher cost (+16 us/row over the parent).
  - Cancelling slices (internal val, one seed, no CI, about 1-2 SE each): +0.0042 on rows at an i0 price change
    (20.8% of rows) and -0.0042 on rows 100+ steps into a quiet epoch (19.2%).
- Rules:
  - A held (forward-filled) state that only refreshes on events is fresh at the event and stale in long quiet
    epochs, and the fast GRU over-trusts it there. Any event-clock input needs an explicit age signal (steps since
    the event) or a decay/gate, or should feed only the head.
  - The premise that a regime-invariant slow clock helps most in high-activity data was not supported (q4 -0.0006).
  - Early-epoch internal-val leads are not evidence. This model led by +0.005..0.008 at epochs 1-3, peaked at
    epoch 5 and ended -0.0008. The innovation models also peaked at epochs 5-6 (L-9). For any added input pathway
    on the 2x128 GRU at lr 1e-3, compare best-epoch values and expect the 8-epoch schedule to overfit.
- Scope/caveats:
  - One seed. The slice effects are hypotheses, not measurements.
  - Tested only on the raw-input wmse GRU, not on top of innovations. Generalised across three event-time ideas in
    L-11.
  - The constraints_ok=false (71.9 us/row) is the scorer's cold-memmap timing artefact (runs/xo-gm1-sig4-1/review.md,
    Timing note). The vault self-check read 48.5 us/row.

### L-11: Event-time re-representations of the input add nothing to the 2x128 GRU. Three structurally different ideas (held event-clock state, time-compression augmentation, decoded event-time path features) all land at about +0.0006 (0.5 noise_std). The GRU already extracts the observable event structure, so further gains must come from the loss/estimator and variance side
- Runs, each vs its own same-seed (seed 2) parent:
  | Run | Idea | Parent | Search | Paired chain CI | Masked | Internal val |
  |---|---|---|---|---|---|---|
  | agg-sig2-1 | sig-2: slow GRU on i0 events, state forward-filled | wmse raw | +0.0003 | [-0.0035, +0.0040] | -0.0013 | -0.0008 |
  | con-sig3-1 | sig-3: quiet rows thinned q ~ U(0, 0.5) | wmse + 0.1 Pearson raw | +0.0007 | [-0.0005, +0.0019] | +0.0002 | -0.00001 |
  | agg-hft2-1 | hft-2: supervised move decoder + 13 path features | wmse + innovations, the current best | +0.0009 | [-0.0022, +0.0041] | +0.0009 | -0.0005 |
- Isolated causal change in each run: one added event-time pathway, input or augmentation. The trunk, loss,
  schedule and seed are unchanged.
- Measured: mean search +0.0006 = 0.5 noise_std, with every CI covering 0. Mean masked -0.0001. All three
  internal-val gains are <= 0, and all three kill criteria are met.
- Two of the three targeted the train-to-vault activity shift. On internal val, the vault-activity-reweighted
  score moved -0.0007 (sig-2) and +0.00005 (sig-3), and the top activity quintile -0.0006 / +0.0007. The activity
  regime is not a bottleneck that event-time representations can fix.
- Why: on the raw GRU, the step-row stream already contains every event, and the GRU learns its own clock from
  it. On the innovation GRU, each move is already delivered linearly (L-12). What the target needs beyond that is
  the unobservable future-price term (L-12), which no re-encoding of the past changes.
- Rules:
  - Do not fund further event-clock states, time warps or hand-built event-path features on this trunk without
    a concrete argument for information the per-row stream lacks.
  - Reasoning that a representation is better is not such an argument. The per-row innovations (L-7) worked
    because they made a linear operation explicit on every row, not because they used event time (L-10).
  - The measured gains so far come from the estimator and the loss: wmse +0.019 (L-5) and the innovation inputs
    +0.006 (L-9).
  - The remaining untested levers are on the variance side:
    - the seed sd of a 2-model gain is 0.0033 (L-9), so a seed or snapshot ensemble of the current best is the
      cheapest expected gain;
    - the innovation model peaks at epoch 5-6 and then overfits (L-9, L-10), so regularisation or the schedule
      is the next lever;
    - between-group calibration and the 0.657 group (L-3, L-5).
- Scope/caveats:
  - One seed each, and the parents differ: two raw-input parents and one innovation parent.
  - The sig-3 augmentation was weak (about 11% of rows deleted; the event share goes from 0.57 to 0.64, the vault
    level), so a stronger time warp is untested but has no supporting trend.
  - The sig-2 slices (+0.004 at event rows, -0.004 deep in quiet epochs, L-10) are the only sub-population signal,
    and they cancel.

### L-12: The relative book encoding does not hide move direction, and the target change on a price event is an observable quote move plus an unobservable future-price term. Label-derived features of the current move add nothing beyond first differences
- Run: agg-hft2-1 stage-1 probes, on train folds only: fit on 500 fold-1-4 seqs, evaluated on 200 internal-val
  seqs (runs/agg-hft2-1/logs/probe_decoder*.json, scripts/hft2_probe*.py at fad9b18). The GRU result is in L-11.
- Isolated causal change: none (data fact). The GRU test is +13 decoded path features on the innovation GRU:
  +0.0009 search, CI [-0.0022, +0.0041], = 0.8 noise_std.
- Measured:
  - sign(dk1 - dk0) on i0 price-change rows, AUC by model:
    - logistic regression on the 52 code differences alone: 0.9963;
    - logistic regression on [cur, prev, diff]: 0.9990;
    - MLP: 0.9962;
    - LightGBM: 0.9996.
  - So direction is linearly readable, and the innovation inputs (L-7) already deliver it.
  - dk1 - dk0 is 0 on 43% of events, +-1 on 43%, +-2 on 3% and +-4..6 on about 5%. Most events are one-sided quote
    changes, not full shifts of both quotes.
  - Decoded momentum vs d:
    - corr of mom4 / mom16 with d: pooled +0.05 / +0.07, per-sequence mean about 0;
    - corr with the 50-step future change of d: -0.03 / -0.04.
  - The oracle momentum from true dk correlates -0.43 / -0.67 with d. That is an identity, since the sum of
    dk1 - dk0 = -2 x the change of d. The decoded path matches the oracle (corr 0.69), so the part that tracks d
    is the future-price term.
- Rules:
  - Supervised decoders of the current observable change are redundant with first differences. A label-derived
    auxiliary is useful only if it targets the future-price component, e.g. an aux head on future-step changes.
  - Stage-2-style pseudo-labels built from decoded past moves cannot track t.
  - When a feature map is fitted on train labels and then fed to a model trained on the same sequences (agg-hft2-1
    fitted its decoder on 500 of the GRU's own training seqs), fit it on disjoint folds or use OOF. Here in-sample
    and held-out sign accuracy agreed (0.994 vs 0.995), so no harm was measurable, but the pattern leaks
    optimism for weaker maps.
- Scope/caveats:
  - The probes are linear correlations. A nonlinear use of the path inside the GRU was tested only once (one
    seed, L-11).
  - The i1 decoder reuses the i0 weights (shared encoding, I-10). Its accuracy on i1 was not measured.

### L-13: On the wmse + innovation GRU, a 6-epoch OneCycle run (annealed final checkpoint) matches the 8-epoch run's early-stopped best epoch within noise at 77% of the training time. The epoch-5 peak (L-9) wastes compute, not score, so use 6 epochs as the default for this trunk
- Runs: cons-ep6-1 (seed 2) vs xo-gm1-sig4-1, and cons-ep6-2 (seed 0) vs rev-xo-s0. Isolated causal change: config
  `epochs` 8 -> 6. Code is 6a73f0a in both arms, with the same seed and data order, so the OneCycle LR curve is the only
  difference.
- Measured:
  - Search: s2 -0.0001, CI [-0.0015, +0.0013], n.s.; s0 +0.0035, CI [+0.0013, +0.0062], significant. 2-seed mean
    **+0.0017 = 1.5 noise_std**. The 2-model seed sd here is 0.0033 (L-9), so the SE of the mean is about 0.0023:
    within noise.
  - Masked: +0.0000 / +0.0006.
  - Per unit: mixed signs, none consistent across both seeds.
  - Internal val at the best epoch: +0.0002 / +0.0000. This does not echo the seed-0 search gain. In L-9, internal
    val ranked seeds the same way as search, so the s0 gain is most likely seed or search-sampling luck.
  - Paired sd of a same-seed schedule change: 0.0007 / 0.0013. This is at the low end of L-4's range.
  - Train time: fit_s 415 -> 320 s. Inference and artifact are identical.
- Mechanism: the 6-epoch val curve rises to the last epoch at both seeds (ep 5 -> 6: +0.0005 / +0.0007). The
  annealed final checkpoint therefore reaches the same level as the 8-epoch mid-LR epoch-5 pick. That removes the
  dependence on best-epoch selection over 256 internal-val seqs, but adds no measurable skill.
- Rules:
  - Within noise, prefer the faster one (protocol section 6). Use 6 epochs for new gru_innov children and for seed or
    snapshot ensemble members (L-11 variance side). Compare new children against same-schedule parents.
  - A "significant" one-seed CI on a schedule tweak is not evidence on its own (L-9). Here one seed gave +0.0035
    (significant) and the other -0.0001.
- Scope/caveats:
  - Only 2 seeds (s1 untested at 6 epochs). Its 8-epoch run peaked at epoch 6 (val 0.43748), the highest
    internal val so far.
  - The search seed gap |s2 - s0| is 0.0015 at 6 epochs vs 0.0051 at 8. On internal val it is 0.0009 vs 0.0007, so
    there is no evidence that the shorter schedule reduces seed spread.
  - Tested on the innovation trunk only. On the raw wmse GRU (peak at epoch 8, L-9) 6 epochs is untested and likely
    worse.
  - 5 epochs and lower peak LR were not tested.

### L-14 (corrected below: the factor is ~1.3, the timeout was a platform outlier): The platform CPU is about 2.1x slower than our scorer node. The 2700 s budget rule (68 us/row local) is wrong: an innovation GRU at 44 us/row local (1,730 s projected) times out on the LB
- Runs: full-xo-1 LB "RUN TIMEOUT ... after 3720 seconds"; xo-gm1-sig4-1 (same solution.py and graph) passed (LB 0.64717).
  Interleaved re-timing, 24 vault seqs, one pinned CPU (runs/diag-timeout/timing_vault.json): full-xo-1 43.96,
  xo-gm1-sig4-1 43.04, cons-gm1-1 30.07 us/row; per-seq spread < 1%; 0 denormals in states or inputs.
- Implied platform/local factor: >= 3720 / (39.4M x 44.0 us) = 2.15 for full-xo-1, <= 3600 / (39.4M x 43.0 us) = 2.12
  for xo-gm1-sig4-1. Both sit at the limit; platform run-to-run noise of a few % decides pass/fail.
- How to apply: 3600 s / 39.4M rows = 91 us/row on the platform = ~42 us/row local at hard failure. With the 75% margin
  the local budget is ~32 us/row (cons-gm1-1 at 30 and the baseline at 33.8 fit; no gru_innov model does). Until the
  scorer constraint is recalibrated, treat ~32 us/row local as the limit and never submit above ~38 us/row local.
- CORRECTION (2026-10-28, platform wall times from the human): the 2.15 factor is WRONG. full-xo-1's timeout was
  a platform outlier. Wall times: baseline-gru-s0, cons-gm1-1 and the other early runs 25-26 min, xo-gm1-sig4-1 37 min,
  full-xo-1f 26 min. Against warm local time x 39.4M rows: baseline 32.9 us -> 1.16-1.20; cons-gm1-1 30.1 ->
  1.27-1.32; xo-gm1-sig4-1 43.0 -> 1.31; full-xo-1f 28.6-31.1 -> 1.27-1.38. The real factor is ~1.3 (no visible fixed
  overhead). full-xo-1 should have taken ~38 min and was killed at 62 (>= 1.6x its expected time), so a single
  platform run can be much slower than usual. A 75% budget does not protect against that; resubmitting does.
  With factor 1.4 (conservative): budget ~49 us/row local, hard failure ~65 us/row.
- Follow-up (same day): scorer recalibrated (PLATFORM_FACTOR 2.15, human approved). The fast gru_innov path
  (exp/speed-1 052f728) brings the innovation GRU to 28.6-31.1 us/row (cpu 2 vault / cpu 7 search; the scorer CPU
  and split shift timing by ~8%). Breakdown: ORT 2-layer core 21.3 us (run_with_iobinding, 4 nodes), numpy
  front-end 4.8 us (10 calls), loop + DataPoint 1.3 us. Further gains need a cheaper core (hidden size, layers).
