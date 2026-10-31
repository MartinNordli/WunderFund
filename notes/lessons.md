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
    Update (2026-10-31): a joint (k0, k1) lattice CE as a training-only aux on the wmse trunk is null (cons-jlat-1, L-19).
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
  - More data points (2026-10-28, later): cons-distill-1 vs cons-ep6-1 has paired sd 0.00046, the new lowest (same
    seed and batch order, target change only, L-15). A same-seed target or schedule change resolves gains of about
    +0.001. Internal val (256 seqs) is much noisier for the same pair: seq-bootstrap sd 0.00096, and chain-level is
    likely about 2x that.
  - Lower bound (2026-10-28): cons-ema-1 vs cons-ep6-1 (same trajectory, only the exported weights are the EMA) has
    paired sd 0.00009, with a prediction shift of rms 0.009 (L-16). When the function barely moves, a CI that
    excludes 0 can sit on a +0.0002 gain. Read the size of the gain, not only the sign of the CI.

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
  - Update (2026-10-28): distilling the seed ensemble into one same-size student does not carry the seed-ensemble
    gain (L-15). The variance-side gain has to be deployed (members), not distilled.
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
    Update (2026-10-31): that aux head was tested (cons-futy-1, horizons 25-200) and is null (L-19).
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

### L-15: Distilling a same-architecture seed ensemble into one same-size student does not carry the ensemble gain to search. The soft target speeds early training, but the annealed schedule reaches the same function. The ensemble's gain is seed variance, which a single student picks up again. Judge distillation on search only: internal val is noisy and tilted toward val-selected teachers
- Run: cons-distill-1 vs cons-ep6-1 (seed 2, 6 epochs, same batch order). Isolated causal change: the training
  target becomes 0.5\*clip(y) + 0.5\*clip(teacher), with weights still |clip(true y)|. The teacher is the in-sample
  mean of xo-gm1-sig4-1, rev-xo-s0 and rev-xo-s1 (packed as ens-xo3-1). Model, inputs and inference are unchanged.
- Measured:
  - search -0.00001 = -0.01 noise_std, paired chain CI [-0.0009, +0.0009] (sd 0.00046), not significant. vs the
    current best xo-gm1-sig4-1: -0.0001 (-0.09 noise_std).
  - Masked +0.0004 vs the parent. Per unit (0.125/0.241/0.469/0.657): +0.0021 / +0.0004 / -0.0001 / -0.0008.
  - The ensemble beats the parent by +0.0037 on search. The student captured 0% of that (<= 24% at the CI upper bound).
  - Internal val: +0.0017, seq-bootstrap [-0.0001, +0.0036], sd 0.00096. The gap shrank every epoch:
    +0.0071 / +0.0061 / +0.0041 / +0.0023 / +0.0020 / +0.0017.
  - Reviewer checks: runs/cons-distill-1/logs/review_check.json.
- Why internal val showed +0.0017 when search showed 0.0000:
  - Most of it is noise. The two differ by about 1.6 combined sd (more at chain level). Inverse-variance pooling
    gives +0.0003 +- 0.0004.
  - The rest is a selection tilt. All three teachers' checkpoints were picked as the best of 8 epochs on the same
    256 internal-val seqs. Teacher minus parent is +0.0055 on internal val vs +0.0037 on search, and the student
    inherits a share of that through its target.
  - It is not a leak: the student never sees val labels.
- What the student did:
  - It moved 36% of the way toward the ensemble on both search and internal val (projection beta 0.36, corr 0.54
    on both).
  - The rest of its shift (rms 0.053) is new seed-like variation, so it is only 15% closer to the ensemble than the
    parent (rms 0.080 vs 0.094).
  - Partly copying the ensemble's function bought no search score. The part of the ensemble that pays (averaging
    away seed-specific error) is not something one SGD run inherits through its target.
- What the shrinking per-epoch gap says:
  - The soft target is a lower-variance target. It helps in the high-LR early phase, like a curriculum.
  - OneCycle annealing averages away that same gradient noise. The 6-epoch curve still rises at epoch 6 (L-13).
  - The converged function is limited by optimisation (seed) variance, not label noise: about 185M training rows
    already average label noise.
  - Supporting evidence: the student's in-sample excess (256 train seqs minus internal val) equals the parent's
    (+0.0081 each), so distillation did not reduce memorisation either.
- The in-sample teacher partly copies labels:
  - Teacher minus parent is +0.0104 on the student's training rows vs +0.0055 held out. About half of what the
    target adds there is the 8-epoch teachers' memorised fit (teacher in-sample excess +0.0130, single
    xo-gm1-sig4-1 +0.0122).
  - That diluted the signal. But the student moved 36% toward the held-out ensemble and still gained nothing on
    search, so target cleanliness is not the bottleneck shown here.
- What a follow-up would need:
  - Cross-fitted (OOF) teacher:
    - Build it only from OOF preds the ensemble arm needs anyway (`src.main oof`, CLAUDE.md), not as a dedicated
      5-fold x 3-seed job.
    - Use fixed-epoch teachers (6-epoch final checkpoints, no val selection).
    - Fund it only if there is first evidence that the student is target-limited, e.g. a final-epoch gain that does
      not shrink with training length.
    - Success: >= +0.002 on search at the annealed final epoch with the paired CI excluding 0 (>= 4x the 0.00046
      paired sd), and repeated at a second seed (L-9).
  - Family-diverse teacher: first show, from stored preds, a packed 2-family ensemble that beats the 3-seed
    gru_innov ensemble by >= +0.004 on search (bias diversity, not seed variance), with member rms differences
    clearly above the parent-to-seed-ensemble rms of 0.094. Even then, expect a same-size student to capture at most about a third
    (this run's beta 0.36).
  - Default: take variance-side gains by deploying members within the runtime budget (L-14: about 49 us/row local),
    for example 2 members or smaller cores, not by distillation.
- Scope/caveats:
  - One seed, alpha 0.5 only, same-size student, same family. alpha 1.0, a temperature or hidden-state matching,
    and a larger teacher than student are untested.
  - The in-sample and internal-val sets are different seqs, so cross-set excesses include a set-difficulty term.
  - Training costs +141 s for the teacher pass, and the teacher file is 763 MB (regenerable; delete after review).

### L-16: Under OneCycle, averaging the weights of one run (EMA, SWA over the tail) adds nothing at the annealed final checkpoint, because the cosine anneal already does that averaging. The EMA moves predictions by 1/15 of a seed difference, almost orthogonally to the seed-ensemble direction. Weight averaging can only pay if it averages different trajectories (A2 soup), and only up to what a prediction ensemble of those same trajectories gains
- Run: cons-ema-1 vs cons-ep6-1 (gru_innov 2x128, wmse, seed 2, 6 epochs). Isolated causal change: the exported weights
  are an EMA of the training weights (decay 0.998, warm-up min(d, (1+t)/(10+t)), updated every step). The raw trajectory
  is bit-identical to the parent (ckpt max abs diff 0.0), so the paired diff is the EMA alone.
- Measured:
  - Search +0.00018 = **+0.16 noise_std**, paired chain CI [+0.00001, +0.00035] (sd 0.00009), significant=false. Kill
    line +0.0015: killed. vs the current best xo-gm1-sig4-1: +0.00009 (+0.08 noise_std).
  - Masked +0.00004. Per unit (0.125/0.241/0.469/0.657): -0.0002 / -0.0001 / +0.0004 / +0.0002.
  - Internal val EMA - raw by epoch: +0.0027 / +0.0037 / +0.0030 / +0.0004 / +0.0005 / +0.00005.
  - Prediction shift vs parent (runs/cons-ema-1/logs/review_check.json, search, rows 99+): EMA rms 0.0094. A seed
    change (cons-ep6-2) moves predictions by 0.141, and the 3-seed ensemble ens-xo3-1 by 0.094. The EMA shift correlates
    0.03 with the ensemble shift (projection beta 0.003). The EMA weights differ from the raw ones by 0.46% relative L2.
- Mechanism:
  - The EMA gain follows the LR. Over epochs 1-3 (high LR) the EMA removes SGD noise and gains +0.003.
  - The EMA half-life is 346 steps, about 1.2 epochs. Over the last 1.2 epochs of the 6-epoch OneCycle (pct_start 0.05,
    cosine), the LR is <= ~11% of peak and ends at ~4e-9. The raw weights barely move there, so the EMA averages
    nearly identical points.
  - So under an annealed schedule, EMA replaces the anneal; it does not add to it. L-13 found the same from the other
    side: the annealed final checkpoint already matches the best early-stopped epoch.
- Relation to L-15 (cons-distill-1, same parent, same day): there a lower-variance target, here lower-variance
  weights. Both gains shrink to zero by the end of the anneal. Together they say that the gap to the 3-seed ensemble
  (+0.0037 on search) is between-trajectory (seed) variance. Nothing inside one SGD run reaches it: the EMA shift is
  orthogonal to it, and the distilled student copied 36% of the ensemble function and still gained 0.
- Rules for weight-averaging ideas (brief A1/A2):
  - Do not run SWA or EMA over the tail of an annealed OneCycle run, at any decay that stays inside the low-LR tail.
    Expect <= +0.0003.
  - EMA/SWA only matter with a non-annealed tail: a constant or cyclic LR, or a mid-schedule snapshot. That is a
    schedule change that competes with the anneal. Run it only if something else needs a high-LR tail. Even then,
    the EMA at epoch 3 (0.4325 internal val) is far below the annealed epoch 6 (0.4360), so EMA does not shorten
    training.
  - A2 (fork-and-average soup) is the only weight-averaging idea that targets between-trajectory variance. Its
    ceiling is the gain of a *prediction* ensemble of the same forked children. Forked children share their first
    epochs, so that gain is likely below the independent-seed +0.0037. Gate it on stored preds first:
    - The children's prediction ensemble must gain >= +0.002 on search over one child.
    - The children's mean shift must have rms of the order of the 0.094 seen for independent seeds.
    - Only then test whether the weight average is linearly connected (the internal-val interpolation probe) and
      whether it keeps most of that prediction-ensemble gain.
  - Default, as in L-15: take variance gains by deploying ensemble members within the runtime budget.
- Scope/caveats:
  - One seed, decay 0.998 only, 6-epoch OneCycle on gru_innov 2x128.
  - A larger decay (e.g. 0.9995, half-life ~1400 steps, about 4.8 epochs) would reach back into the high-LR phase.
    It was not tested and would more likely hurt the final checkpoint than help it.
  - EMA under an 8-epoch schedule, a constant LR or label-noise-heavy targets was not tested.
  - Same-trajectory paired sd here is 0.00009 (L-4 lower bound). Same-trajectory comparisons resolve effects of
    +0.0002, but such effects are not worth deploying.

### L-17: Under the 8-epoch best-epoch rule, a regulariser's search gain on the gru_innov trunk is mostly whether it moves the selected checkpoint into the annealed tail (the L-13 effect). The level-decoupled loss + recurrent DropConnect recipe gains in proportion to how early the same-seed base stopped, and nothing when the base already stopped late. Judge regularisers at the 6-epoch annealed final checkpoint. Of the stack, only the level loss shows a small, consistent, mask-leaning gain
- Runs: xo-lvwd-1 (s2), xo-lvwd-2 (s0), xo-lvwd-1-rs (s1). Recipe: gru_innov 2x128, wmse, 8 epochs, level_lambda 1.0,
  weight_drop 0.25, locked_drop 0.1, code exp/xo-lvwd-1 430bc1c. Same-seed 8-epoch bases: xo-gm1-sig4-1, rev-xo-s0,
  rev-xo-s1. Ablation: xo-lvwd-2-abl (s0, level loss only, 8 epochs). Components: cons-level-1/-2/-3 (level loss,
  6 epochs) and cons-wdrop-1 (dropout, 8 epochs). 6-epoch bases: cons-ep6-1/-2 (L-13).
- Isolated causal change: config only (level_lambda, weight_drop, locked_drop). Seed, data order and epoch count
  equal the base. All three terms are off at inference; the ONNX graph and solution.py are unchanged.
- Measured. All-rows and masked search deltas are differences of score.json values; noise_std 0.00114.
  | seed | recipe vs same-seed 8-ep base | masked | best epoch base -> recipe | int. val base -> recipe |
  |---|---|---|---|---|
  | s2 | +0.0010, CI [-0.0014, +0.0036] | +0.0030 | 5 -> 7 | 0.4358 -> 0.4378 |
  | s0 | +0.0053, CI [+0.0019, +0.0093] | +0.0026 | 5 -> 8 | 0.4350 -> 0.4348 |
  | s1 | -0.0001 (no paired CI vs rev-xo-s1) | -0.0004 | 6 -> 6 | 0.4375 -> 0.4352 |
  - 3-seed mean **+0.0021 = 1.8 noise_std**, seed sd 0.0029, SE 0.0016 (t 1.3): not significant. Masked mean
    +0.0017 (SE 0.0011).
  - vs the 6-epoch default (L-13, 2 seeds): +0.0011 / +0.0017, mean +0.0014 = 1.2 noise_std. Masked +0.0030 / +0.0020.
  - The gain orders exactly by how early the base stopped. Base epoch 5 of 8 (OneCycle LR still ~1/3 of peak; s0, s2)
    leaves room. Base epoch 6 (~1/6 of peak; s1, the highest internal val of any base) leaves none, and the recipe
    also stops at epoch 6 there.
  - Ablation at s0 (xo-lvwd-2-abl): the level loss alone at 8 epochs gives -0.0004 / masked -0.0001 vs rev-xo-s0.
    It picks epoch 6 (val falls at epochs 7-8) and lands 0.0039 below cons-ep6-2. Adding the dropout (xo-lvwd-2 vs
    abl) gives +0.0056, CI [+0.0022, +0.0094]. Val then rises to epoch 8 (annealed). That gain sits in the large units
    (0.469/0.657: +0.0081/+0.0082), the same units the 6-epoch schedule alone lifts at s0 (cons-ep6-2 vs rev-xo-s0:
    +0.0059/+0.0034). The schedule alone recovers +0.0035 of the s0 +0.0053.
  - Level loss at 6 epochs (annealed final checkpoint): cons-level-1 (lambda 0.5, s2) +0.0011 [-0.0005, +0.0026],
    cons-level-2 (0.5, s0) +0.0005 [-0.0006, +0.0016], cons-level-3 (1.0, s2) +0.0006 [-0.0015, +0.0027]. Masked
    +0.0014 / +0.0009 / +0.0021. Inverse-variance pooled all-rows +0.0007 +- 0.0004. Two of the three share seed 2
    and their parent, so the true SE is larger.
  - Unit 0.241 is above the same-seed 8-epoch base in all four level-loss runs (+0.0032 / +0.0047 / +0.0074 /
    +0.0049 abl). Each value is noisy (101 seqs, no CI). This is the small-unit row type the mask weights up (I-22).
  - Seed spread on search: recipe sd 0.0011 (0.43986 / 0.43894 / 0.43768) vs 0.0027 for the 8-epoch bases. The
    recipe's 3-seed mean (0.43883) equals the current best's single score. Internal val does not narrow (recipe
    0.4378 / 0.4348 / 0.4352). The narrowing is mostly the weak s0 base fixed by a late checkpoint, not lower variance.
- Rules:
  - On this trunk, credit no regulariser with an 8-epoch gain until it is compared at 6 epochs or with the same-seed
    6-epoch base. Under best-of-8 selection on 256 internal-val seqs, "the best epoch moved to 7-8" is itself the
    effect (L-13).
  - Default for new gru_innov children and seed-ensemble members: 6 epochs (L-13) plus the level-decoupled loss
    (level_lambda 0.5 or 1.0; the two cannot be told apart). It costs 0 us/row and ~0 training time, is positive in
    3/3 annealed runs and leans masked/small-unit. Expect about +0.001 all-rows and +0.0015 masked, within noise per run.
  - DropConnect + locked dropout is not a default. At 8 epochs its measurable job is to postpone the best epoch,
    which 6 epochs does with 24% less training time (fit 320 vs 419 s). Its own effect at an annealed checkpoint is
    unmeasured: 6 epochs + dropout is untested, and the s2 crossover vs cons-level-3 is +0.0005 [-0.0010, +0.0021].
  - A paired chain CI between two seeds of one recipe can exclude zero (xo-lvwd-1-rs vs xo-lvwd-1: -0.0022
    [-0.0040, -0.0004]). Read cross-seed CIs as seed draws, never as evidence for a technique (L-4, L-9).
- Scope/caveats:
  - Audit (2026-10-31, runs/cons-level-1/review.md): the level term is a training-loss term only (sequence means of
    y enter the loss, never the forward pass); no leakage. cons-level-1/-2 export the annealed epoch 6, but
    **cons-level-3 exports epoch 5** (internal val tie 0.436535 vs 0.436520, strict `>`), so "annealed final
    checkpoint" holds for 2 of the 3 level-loss runs.
  - 3 seeds for the stack and 1 ablation seed (s0). There is no s1 6-epoch base, so the s1 point is vs 8 epochs only.
  - Expected LB (I-22, masked gain): about +0.002 over the 8-epoch recipe without regularisers and +0.001 to +0.002
    over the 6-epoch default. Both are below a readable LB delta (~0.005), so this is no submission reason on its own.
  - xo-lvwd-1-rs and xo-lvwd-2-abl show constraints_ok false (73.6 / 74.4 us/row, projected 4057 / 4104 s). That is a
    node artefact: they were timed on a shared Xeon 6248R (load ~21), not the Xeon 8470 the PLATFORM_FACTOR was
    calibrated on. The graph is the same as xo-lvwd-1 (30.8 us/row, ok): same model.onnx size (947,906 B) and a
    byte-identical solution.py. Re-time on the 8470 before deploying either run as an ensemble member.

### L-18: At the 6-epoch annealed budget the gru_innov trunk is fit-limited, so robustness levers that trade fit for flatness or for a shift tilt lose score and buy nothing back on the vault-like views. SAM (rho 0.05) underfits. Density-ratio sequence weights from a near-perfect train-vs-vault classifier (AUC 0.99) collapse the ESS and hurt every view, the vault-tilted ones included. Gains in the shifted period must come from adding labelled data from that period, not from reweighting train
- Runs, both mutations of cons-ep6-1 (gru_innov 2x128, wmse, seed 2, 6 epochs, same data order). Both are based on
  970f168 (exp/speed-1). Its training code is the parent's 6a73f0a plus a NaN-target guard that is a no-op on train.
  - rs-c5-1 (idea c-5, 5670ca5). Isolated change: standard SAM. Each step: gradient at w + rho*g/||g||, applied at w
    with the AdamW + OneCycle step. Config `sam_rho` 0.05.
  - rs-gm4-1 (idea gm-4, human approved, d77a284). Isolated change: each training sequence's wmse terms are scaled by a
    self-normalised weight w = clip((p/(1-p) * n_tr/n_va)^0.5, 0.2, 10), renormalised to mean 1. p is the out-of-fold
    P(vault | 448 per-sequence feature summaries) from a LightGBM fitted on train_X vs vault_X, features only, with
    chain-grouped train folds.
  - In both runs inference is unchanged: same fast-path solution.py and same graph as cons-level-1.
- Measured. Search deltas vs cons-ep6-1 (0.43874, masked 0.55664, vault_mix 0.49515); noise_std 0.00114.
  | run | all-rows (paired chain CI) | noise_std | masked | vault_mix | units 0.125/0.241/0.469/0.657 | int. val ep6 |
  |---|---|---|---|---|---|---|
  | rs-c5-1 | -0.0024 [-0.0044, -0.0005] | -2.1 | -0.0003 | -0.0024 | -0.0022/-0.0069/-0.0045/-0.0004 | -0.0030 |
  | rs-gm4-1 | -0.0057 [-0.0079, -0.0033] | -5.0 | -0.0042 | -0.0049 | -0.0028/-0.0072/-0.0075/-0.0082 | -0.0074 |
  - vs the current best xo-gm1-sig4-1: -0.0025 / -0.0058. vs cons-level-1 (default parent): -0.0034 / -0.0067.
  - SAM: internal val is behind the parent at every epoch (-0.0049, then -0.0027 to -0.0032 from epoch 2 on). The train
    loss at w is also higher (1.3579 vs 1.3460 at epoch 6). Both curves still rise at epoch 6. This is underfitting
    inside a fixed budget, not a flatter minimum at equal fit. The training step costs 1.6x (probe, same node).
  - Weights: the classifier OOF AUC is 0.994. The median train p is 0.0011. 79% of the fit sequences sit at the lower
    clip, and the final weights span 0.60..29.8. **ESS 2220 of 9281 (0.24).** On the 448 summaries the mean SMD to
    vault only drops 0.268 -> 0.202 (max 0.71 -> 0.54). The volume-level gaps that drive the AUC barely move.
  - The view that weights internal val toward vault-like sequences also falls (-0.0054; ESS 89, noisy). On search,
    masked and vault_mix fall by 0.73x and 0.86x of the all-rows loss. All four views fall, and the loss is spread
    over every unit.
- Mechanism:
  - The trunk does not overfit in a way a regulariser can fix (L-15: the converged function is limited by seed
    variance; L-16: the anneal already does the averaging; L-17: regularisers only help by moving the checkpoint).
    SAM's extra ascent step therefore acts as a fit penalty, and a 6-epoch annealed budget has no slack to absorb it.
  - The importance-weighting result is what F1.1 in notes/retrieval/2026-10-31-brief.md predicts for any weight
    h(x) that depends on features only. The flexible model's optimum f* = E[|y|y|x]/E[|y||x] does not depend on h
    (Shimodaira 2000), so reweighting only adds variance, here at ESS 0.24.
  - With AUC 0.99 there is almost no overlap. Most of the separability is period-level drift that no reweighting of
    train can reproduce (I-11). The weights fall on a few train sequences that happen to look like the vault, and
    they do not reproduce the vault's conditional relationships.
- Rules:
  - Do not fund feature-only covariate-shift or mask-emulator reweighting of train on this trunk (brief F1.1, I-20),
    at any tau. tau 0.25 (ESS 0.61) is untested, but it closes even less of the gap, and by F1.1 its expected gain is
    <= 0.
  - F4.2 (vault-period-weighted final retrain): drop the part that upweights "the train chains most vault-like under
    the adversarial classifier". This run is that part, and it lost on every view. Only the part that oversamples
    the real, labelled valid sequences remains. It adds shifted-period labels, which is the one lever with a
    measured LB gain (full retrain +0.004, I-22). Keep that tilt mild and state its ESS: x3 on the 1873 vault
    sequences in a train+search+vault retrain gives ESS 0.77, against 0.24 here. It can only be validated on the LB.
  - Do not fund SAM or other sharpness/flatness regularisers at the fixed 6-epoch budget. If one is ever retried, it
    must beat the parent's internal val by epoch 6 and must not raise the final train loss (rho <= 0.01, or SAM only
    in the anneal). Prior: low.
  - Read "robust" ideas through all-rows search first (I-22). A loss that is smaller under the mask (rs-c5-1: masked
    -0.0003 vs all-rows -0.0024) is not a robustness gain. The masked diagnostic has no CI, and here it did not go
    positive.
- Scope/caveats:
  - One seed each, with same-seed paired CIs (L-4: same-seed paired sd 0.0010 / 0.0012). The losses are 2.1 and 5.0
    noise_std with CIs that exclude zero, but a second seed was not run (L-9).
  - One rho (0.05) and one tau (0.5). rs-gm4-1 does not separate the cost of the ESS loss from the cost of the tilted
    distribution. A random-weight control with ESS 0.24 would separate them, but it is not worth GPU time.
  - The vault-like views here are search-side proxies (emulated mask, unit mix) and internal val. The vault itself
    is a separate period (I-11). rs-gm4-1 fitted its weights on vault_X (features only, human approved), so its
    sealed vault score is transductive, not a clean holdout. Do not use it in final selection.
  - Both scores show constraints_ok false (72-74 us/row). That is the shared Xeon 6248R node artefact (L-17 caveat):
    the graphs are identical to cons-level-1, which measured 30.7 us/row on the 8470.

### L-19: On the wmse + innovation GRU, training-only auxiliary targets (future-step heads, a joint tick-lattice CE) and label-free input/weight regularisers (speckled input masking, AdamW weight decay 0.1) are nulls. None moves all-rows search by more than 1.1 noise_std, and the masked diagnostic stays within +-0.0003. The trunk is fit-limited (L-18), so an extra training signal that the exported core cannot use, or a fit penalty, buys nothing
- Runs. Each is a same-seed (s2, plus one s0 rerun) mutation with the same batch order. Aux heads are built after the
  trunk (trunk init and RNG unchanged) and are dropped at export, so the graph and solution.py are unchanged.
  | run | change | parent (epochs) | all-rows (paired chain CI) | noise_std | masked | int. val | best ep |
  |---|---|---|---|---|---|---|---|
  | cons-futy-1 | aux heads on clip y[s+h], h 25/50/100/200, weight 0.5 | cons-ep6-1 (6) | -0.0003 [-0.0016, +0.0011] | -0.2 | +0.0002 | -0.0004 | 6 -> 6 |
  | cons-jlat-1 | joint (k0, k1) lattice CE, 0.469/0.657 groups, lambda 0.3 | cons-ep6-1 (6) | -0.0010 [-0.0031, +0.0012] | -0.9 | +0.0002 | -0.0014 | 6 -> 6 |
  | cons-speckle-1 | speckle p 0.15 + column drop 0.05 + i1-volume block drop 0.1 | xo-gm1-sig4-1 (8) | -0.0012 [-0.0034, +0.0010] | -1.1 | +0.0002 | +0.0007 | 5 -> 7 |
  | cons-wd-1 | AdamW weight_decay 0 -> 0.1 | xo-gm1-sig4-1 (8) | -0.0001 [-0.0005, +0.0002] | -0.1 | -0.0001 | 0.0000 | 5 -> 5 |
  | cons-wd-2 | same, seed 0 | rev-xo-s0 (8) | +0.0005 [+0.0001, +0.0009] | +0.4 | +0.0003 | +0.0005 | 5 -> 5 |
  - Mean of the five: **-0.0004 all-rows = -0.37 noise_std**, masked +0.0002. Nothing reaches a kill line.
- Per idea:
  - Future-step aux (the L-12 proposal: target the unobservable future-price term): the shared trunk is not
    improved by having to forecast y at s+25..s+200. Per unit +0.0016 / +0.0015 / -0.0014 / -0.0008: no structure.
  - Joint lattice (the L-3 open question): the 0.469 / 0.657 groups it targeted moved -0.0021 / +0.0001, and the
    untargeted 0.241 group lost -0.0055. As an aux on the wmse trunk it carries no between-target parity information
    that wmse misses.
  - Speckle masking: it moved the best epoch 5 -> 7 and still lost on every unit (-0.0001 / -0.0015 / -0.0013 /
    -0.0014). That contrasts with DropConnect, which gains only through the later checkpoint (L-17). Input
    corruption is a fit penalty here, like SAM (L-18).
  - Weight decay 0.1 at lr 1e-3: paired sd 0.0002 (L-4 lower-bound regime, as the EMA in L-16). The function barely
    moves and the epoch-5 peak stays. The s0 CI excludes 0 at +0.0005, but that is the "read the size, not the
    sign" case of L-4.
- Rules:
  - Do not fund further training-only aux heads on this trunk (future targets, lattice/distributional aux, decoded
    labels: L-12, L-15) without a mechanism that changes what the exported core can compute. Aux heads that are
    dropped at export only reshape the trunk features, and the trunk is not representation-limited at this budget.
  - Do not fund input-corruption augmentation (speckle, column/block dropout) or weight decay <= 0.1 as
    regularisers. Larger weight decay is untested but falls under the L-18 prior (fit-limited, low).
- Scope/caveats:
  - One seed per idea (two for weight decay), one strength each. futy and jlat ran without the level loss (the
    6-epoch base before L-17); speckle and weight decay ran at 8 epochs, which L-17 says to avoid for regularisers.
    Speckle at 6 epochs is untested, but its 8-epoch result already includes the later-checkpoint benefit.
  - cons-wd-1/-2 run the old 6a73f0a inference path (45.8-46.2 us/row). Training-only changes, so the fast path applies.

### L-20: Width is near-flat around hidden 128 on the 6-epoch gru_innov trunk (96: -0.0046, significant; 160: +0.0007, n.s.), and a 2-member pair of shrunk cores only buys back the shrink penalty. Packing full-size members runs into a cache cliff (3 x 2x128 = 140 us/row). So the seed-ensemble gain (+0.0036) is not deployable as distinct members under the budget. Shared-weight members (MIMO K=3, BatchEnsemble K=4) do not deploy it either: splitting one 2x128 weight budget across K members costs each member as much as averaging recovers, so every member-parallel scheme on this fit-limited trunk nets zero
- Runs (all seed-matched to cons-ep6-1 / cons-ep6-2, 6 epochs, config-only on acdd9be unless noted):
  | run | what | all-rows vs reference | masked | us/row | MB |
  |---|---|---|---|---|---|
  | pair96-s2 | hidden 96, s2 | -0.0046 [-0.0069, -0.0024] vs cons-ep6-1 (-4.0 noise_std) | -0.0007 | 26.6 | 0.53 |
  | ens-pair96-1 | packed mean of 2x96 s2 + s0 (970f168) | +0.0044 [+0.0031, +0.0058] vs pair96-s2; **-0.0002** vs cons-ep6-1 (no CI) | +0.0015 vs cons-ep6-1 | 42.0 | 1.06 |
  | tuned-h160-1 | hidden 160, s2 | +0.0007 [-0.0014, +0.0028] vs cons-ep6-1 (+0.6 noise_std) | +0.0025 | 39.5 | 1.21 |
  | ens-xo3-1 | packed mean of 3 x 2x128 (8-epoch seeds 2/0/1) | +0.0036 [+0.0015, +0.0055] vs best seed | +0.0042 | **140.6** | 2.51 |
  | ts-e1-1 | BatchEnsemble K=4 sharing all 2x128 weights, level loss, s2 (8f5ebf0) | +0.0003 [-0.0020, +0.0026] vs cons-level-1 (+0.3 noise_std) | +0.0005 | ~45.5 (1.48 x parent) | 0.96 |
  - Internal val: 2x96 0.4311, 2x128 0.4360, 2x160 0.4361.
  - Not reviewed here: tuned-lr112-1 (2x112 low-rank r64 member) -0.0023 vs cons-level-1 (CI [-0.0046, +0.0000]),
    which matches the 2x96 penalty.
- Isolated causal change: the hidden size (single models), or equal-weight averaging of stored member preds in one
  packed lean graph (ensembles). No member was fitted on search.
- Measured, shrink vs pair: the 2x96 shrink costs -0.0046 all-rows (units 0.241 / 0.469: -0.0105 / -0.0095).
  The 2-member average gains +0.0044 over a member. The net is -0.0002 against one 2x128 at +11 us/row. The shrink
  cost is almost all in all-rows. Masked, the member loses only -0.0007 and the pair nets +0.0015, which misses
  the +0.003 masked hypothesis.
- Measured, timing: ORT core only, random weights (runs/speed-1/menu.py, 2026-10-28 scorer node, before the move to the slow 6248R node): 2x96 16.9, 2x128 20.8,
  2x160 29.5, 2x192 45.9, 2x256 114, 2 cores 2x96 31.6, 2 cores 2x128 56.6, 3 cores 2x128 120.7 us/row. Above
  ~1.3 MB of weights (L2 is 2 MB per core) the cost grows superlinearly. So ens-xo3-1 (140.6 measured, 7757 s
  projected) breaks the hard limit, and 2 x 2x128 (about 62 with the front-end) breaks the 49 us/row budget and
  sits just under the ~65 us/row hard failure.
- Pattern, diagnostic only (masked has no CI): wider and ensembled models gain more on the emulated mask than on
  all rows (h160 +0.0025 / +0.0007; pair +0.0015 / -0.0002; ens-xo3 +0.0042 / +0.0036; DropConnect cons-wdrop-1
  +0.0018 / +0.0004). Capacity and variance reduction lean toward the masked (small-unit, vault-like) rows, as the
  level loss does (L-17).
- Rules:
  - Do not fund shrunk-member pairs (2x96, 2x112 low-rank). The penalty for shrinking a member equals the pair's
    variance gain.
  - Variance-side gains can only be deployed through shared-weight members (one core run at batch K costs about
    1.5x K=1; runs/probe-jax notes): BatchEnsemble or MIMO-style. MIMO K=3 at H 128 already failed (cons-e2-1,
    -0.0062, heads starved). The distinct-member route is closed under the budget unless members are under
    ~0.65 MB each.
  - Shared-weight route, closed too (ts-e1-1, idea e-1): BatchEnsemble K=4 on the batch axis of the stock GRU
    node (per-member input scale + one-hot gate bias on layer 1, inter-layer scale, per-member heads, random-sign
    init, per-member loss) is +0.0003 [-0.0020, +0.0026] all-rows vs its same-seed parent cons-level-1
    (+0.3 noise_std), masked +0.0005, units 0.125/0.241/0.469/0.657: -0.0011 / -0.0042 / -0.0006 / +0.0030. The
    members stay diverse (pairwise rms 0.111 at the end of the anneal, 0.79 of the independent-seed spread
    0.141), and averaging adds +0.0030 internal val over the mean member. But each member is -0.0024 to -0.0028
    below the solo parent, so the net is +0.0005 internal val. This is the same zero-sum as the shrunk pair
    (-0.0046 member, +0.0044 average) and MIMO (members starved): on the fit-limited trunk (L-18) the members pay
    for their diversity with the shared capacity. Do not fund more K/init/fast-weight variants of e-1 at H 128.
    A shared core wide enough not to starve the members (H 160 at batch 4: about 1.5 x 39.5 us) breaks the budget.
  - Batch-K cost on the stock ORT GRU node is about 1.5x K=1. Interleaved same-process pinned A/B
    (runs/ts-e1-1/timing/ab.py) gives 1.483 trained and 1.497 random-weight, per-rep spread +-0.004. It was
    measured on the loaded 6248R (1 MB L2), not on the scorer-class CPU, so 45.5 us/row is a projection only.
  - hidden 160 is the only width step that fits (39.5 us/row, 1.21 MB, near the cache knee). It is +0.0007 n.s. on
    one seed. It is worth a second seed only as part of a final full-data model where its masked lean matters. Do
    not fund it as a search-score lever.
  - When an ensemble's score.json says significant=true, check which parent the CI is against. ens-pair96-1's CI is
    vs its weaker member, not vs the single 2x128 it has to beat.
- Scope/caveats:
  - One seed per width (s2). pair96-s0 was never scored alone, so the pair's per-member spread is unknown.
  - ens-xo3-1 members are 8-epoch models and the others are 6-epoch. The 3-seed gain over the 6-epoch default is
    not measured.
  - The timing menu uses random weights and the ORT core only. The front-end adds about 5 us/row (L-14).

### L-21: Never replace the label with a hindsight teacher's estimate. A strong cross-fitted hindsight teacher (h = 200, WP 0.85) is still a biased estimator of the causal component, and a student trained only on its targets learns that bias as signal (-0.045 search). Gate a teacher on whether its error is orthogonal to causal predictions, not on its hindsight WP
- Run: cons-d7-1 vs cons-level-1 (seed 2, 6 epochs, level loss 0.5, final checkpoint; input constants and the
  ONNX graph are identical, so only the training target changed). Isolated causal change: the student's target
  is T^, its row weight is D^, and it never sees y. T^ and D^ come from a 4-output gru_innov teacher trained on
  labels delayed by 200 rows and read out at r+200. The teacher is cross-fitted on chain-disjoint fold halves
  ([1,2] / [0,3,4]).
- Measured:
  - search -0.0453 = -39.7 noise_std, paired chain CI [-0.0513, -0.0395]. Masked -0.0325.
  - Per unit 0.125 / 0.241 / 0.469 / 0.657: -0.051 / -0.060 / -0.061 / -0.052. The loss is uniform, and the
    0.657 group the idea targeted has no gain.
  - Internal val -0.047, with a deficit at every epoch.
- Not a bug. Reviewer checks are in runs/cons-d7-1/review/*.json:
  - WP(y[r], T^[r+k]) peaks at k = 0..+1 (0.82-0.88), and k = +1 is flat to 2e-4, as expected for a label that
    is constant on price epochs.
  - Rolling T^ across sequences gives WP about 0.
  - Rows < 99 and >= 19800 keep the raw recipe. 99.7-99.9% of the middle rows are replaced. No T^ is NaN where y
    is finite.
  - Internal val is not in the student's training set.
  - Shapes match train_y, there are 5 fold values, and both halves were written.
- Mechanism, on internal val held out from teacher 0, with |y| weights:
  - If T^ were the wmse-optimal E_w[y | x_{<=r+200}], then y - T^ would be |y|-orthogonal to any causal
    prediction.
  - It is not. Regressing y - T^ on the causal parent gives slope 0.14 / 0.11 (corr 0.12 / 0.09), and T^
    keeps only 86-89% of y's slope on the parent.
  - The student is 0.80 x parent + S_perp, where S_perp carries 24% of the student's variance. S_perp
    correlates +0.21 with the teacher error T^ - y and +0.02 with y.
  - 0.872 x 0.449 + 0.489 x 0.025 = 0.404 reproduces the student's WP exactly. The whole loss is dilution by
    teacher error that is predictable from causal inputs.
  - The variance cut the idea expected is real (the residual is 30% of label variance), but it does not matter.
    Label noise is not the bottleneck on this trunk, because about 185M rows already average it (L-15).
- Rules:
  - Do not train the deployable model on teacher targets that exclude y. That covers hindsight teachers,
    smoothed labels and pseudo-labels.
  - Any target-substitution idea must first pass a bias gate on held-out train rows: |slope of (y - T^) on the
    causal parent| < 0.02, and slope(T^ on parent) / slope(y on parent) within 0.98-1.02.
  - A high teacher WP (the d-7 stage-0 gate) measures hindsight power, not causal unbiasedness. Do not use it as
    the gate.
  - The implementer's follow-up (T^ = parent + a cross-fitted residual teacher) has a low prior given L-15. Fund
    it only if it passes the gate above.
- Scope/caveats:
  - One seed, h = 200 only.
  - The teacher has the student's 2x128 architecture. It must carry row-r information for 200 steps, which may
    cause part of the attenuation.
  - The teachers saw only 40-57% of train.
  - A larger teacher, a smaller h, or a mixed target (alpha y + (1 - alpha) T^) is untested.
  - The 0.12 residual corr only measures teacher bias along the parent direction. S_perp shows most of it lies
    in other causal directions.
