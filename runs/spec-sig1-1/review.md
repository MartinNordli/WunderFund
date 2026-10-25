# Review: spec-sig1-1 (idea sig-1: lattice categorical head + |y|-weighted f* decode)

Parent and current best: baseline-gru-v2-s2 (git 7dfb353). Experiment git_ref: 68bbf3f. Arm: tuned_specialist, seed 2.
I did not write this code. Not a new best, so no seed rerun and no ablation run were launched.

**Verdict: accept_with_caveat.** The run is valid: it is causal, fits only on train labels, the parity of the
submission path holds and all constraints pass. The result is not significant, and the idea's own kill criterion
is met on both legs, so the node should be killed. The caveats concern what the kill covers: the joint (s, delta)
lattice was not tested, there is one seed, and the E_P-decode ablation preds were not scored.

| | parent v2-s2 | spec-sig1-1 | delta |
|---|---|---|---|
| search all-rows | 0.41276 | 0.41583 | +0.0029 (gain_norm 2.69; paired chain-bootstrap 95% CI [-0.0045, +0.0098], sd 0.0035; significant=false) |
| search masked | 0.53564 | 0.53804 | +0.0024 |
| unit 0.12543 (114 seqs) | 0.5885 | 0.5822 | -0.0063 |
| unit 0.24133 (101 seqs) | 0.5152 | 0.5061 | -0.0091 |
| unit 0.46854 (400 seqs) | 0.3776 | 0.3532 | **-0.0245** |
| unit 0.65687 (455 seqs) | 0.2454 | 0.2567 | +0.0113 |
| us/row | 32.5 | 44.1 | +11.6 (+36%) |
| parity max abs | 8.3e-6 | 1.6e-5 | (tolerance 2e-3) |
| artifact MB | 0.68 | 0.80 | |

Seed spread of the per-unit scores across baseline-gru-v2-s0/s1/s2 (sd over 3 seeds) is 0.0002 / 0.0017 / 0.0020 /
0.0018. The 0.469 drop is about 12 seed-sd and the 0.657 gain about 7. The 0.125 and 0.241 drops are about 25 and 5
seed-sd. Per-unit sampling CIs are not available from the scorer, so these ratios use seed noise only.

## 1. Idea match
- [x] Head: `Linear(128, 4 + 2*4*33)` on the unchanged 2x128 GRU trunk. It gives 4 group logits and per-target,
  per-group categoricals over k. The padding is masked with -1e4 before the softmax. Optimiser, OneCycle schedule,
  8 epochs, batch size, val split and seed are the parent's (config differs only in model/loss).
- [x] Loss: plain CE on required rows (step >= 99), CE(g) + CE(k0|g_true) + CE(k1|g_true), with no |y| weighting.
  This matches the idea ("proper scoring rule, no row weighting").
- [x] Decode (in forward(), therefore in the ONNX graph): num = sum_g P(g) sum_k p(k|g) |y_c| y_c and
  den = same with |y_c|, f = num / max(den, 1e-6), y_c = clip(u_g k, -2, 2). This is the f* formula of I-1/sig-1. I
  re-derived it: maximising |y_c|-weighted Pearson over f(x) gives f = E[|y_c| y_c | x] / E[|y_c| | x] + const.
  - Denominator guard: f is a convex combination of y_c values in [-2, 2], so it is bounded whatever den is. If
    den < 1e-6 then |num| <= 2 den and the output stays in [-2, 2]. The metric's prediction clip never triggers.
  - The "ep" mode (E_P[y_c]) is used only for preds/search_ep.npy and an internal-val log line. The decode_mode is
    reset to "fstar" in `finally` before export, which is confirmed by the parity below.
- [x] Deviation 1, clip bounds K = 16/9/5/4 instead of 16/8/4/3: **correct.** Merging the classes beyond K is exact
  only if u_g K_g >= 2. 0.24133*8 = 1.93, 0.46854*4 = 1.87 and 0.65687*3 = 1.97 all fall short. ceil(2/u) gives
  16/9/5/4, and the top class decodes to exactly +/-2.
- [~] Deviation 2, per-target k heads instead of the joint (s, delta) lattice: **acceptable, but it narrows the
  test.**
  - The f* decode needs only the per-target marginals, so the decode is unaffected.
  - The idea's parity argument is not tested: the coupling between s = k0+k1 and delta, used as a structured
    training signal.
  - The kill therefore covers "per-target lattice CE + f* decode" and not the joint-lattice head. The implementer's
    cost argument (1652 vs 148 logits, about 13x the head matmul) is sound given the observed +11.6 us/row for 268
    outputs.
- [ ] The optional MSE regulariser head was not used. It was optional in the idea.

## 2. Leakage
- [x] Future information:
  - nn.GRU is unidirectional and nothing else is added: no conv, attention, windows, smoothing or per-sequence
    normalisation.
  - P(g) is a softmax over head(h_t), and h_t depends only on rows <= t. The group is therefore inferred causally
    at inference.
  - The sequence-level group label is used only as a training target inside `loss()`, computed from the batch's
    own train labels, and never as an input. `forward()` takes no y.
- [x] Target information in features: none. The inputs are the raw 112 features.
- [x] Fitting outside train: fit loads `load_split("train")` only.
  - `audit_units` (probe stage) reads train_y only.
  - search_X and vault_X are read only in stage_predict, after fit.
  - Nothing is fitted on them: no scalers, PCA or pseudo-labels.
  - Best-epoch selection uses the 256 fold-0 train sequences, as in the parent.
- [x] seq_ix / identity: not used as a feature. solution.py uses seq_ix only to reset the hidden state.

## 3. Label access
- [x] `git diff 7dfb353 68bbf3f` touches only src/main.py, src/models/__init__.py, src/models/gru_lattice.py and
  src/train.py. It has no references to the secure dir, sealed, eval/, data/splits/, search_y or vault_y.
- [x] The logs (stdout.log, train.log, launch.log) and the writeup contain none of these either.

## 4. Scorer and constraints
- [x] score.json exists with constraints_ok=true and no failures.
  - parity_max_abs_diff 1.58e-5 (vault, 4 seqs, row-by-row ONNX vs batched fp32 GPU). The implementer measured
    1.18e-5 on search seq 0.
  - us_per_row 44.1, so the projected runtime is well under the 68 us/row budget. runtime_s 1738.
  - artifact_mb 0.80, peak_mem 128 MB.
- [x] Same code path: export uses the shared StepWrapper around `LatticeGRU.forward()`, so the decode is inside the
  graph.
  - solution.py is the unchanged generic template.
  - The E_P preds differ strongly from f* (corr 0.82). A parity of 1.6e-5 therefore shows that the exported graph
    is the f* decode that produced preds/search.npy.
- [x] Determinism: selfcheck and the row-by-row check both report deterministic=true. Threads are pinned to 1.
- [x] stdout.log also contains an earlier mini "all" run (config_hash 064653d5484b, 1 epoch). The final run
  (a505dd45718c, matching the record) overwrote its preds, ckpt and submission. Harmless.

## 5. Significance and the kill
- [x] gain_norm 2.69 > 2, but the chain-level paired CI [-0.0045, +0.0098] includes 0, so significant=false. The
  CI sd (0.0035) is about 3x noise_std (0.00114): seed noise understates the sampling noise of a diff (L-4).
- [x] Kill criterion of sig-1 met on both legs:
  - all-rows +0.0029 and masked +0.0024 are both below +0.005;
  - the 0.469 large-unit group drops 0.0245, which exceeds 0.01.
- **Does the still-rising val curve undermine the kill? No, for the tested budget.**
  - The schedule is OneCycle (cosine to about 0) over 8 epochs, so the last epoch is the anneal tail. The epoch
    7->8 gain is +0.0002 internal-val WP for the lattice and also +0.0002 for the parent (0.40605 -> 0.40622).
    Both curves are equally flat, and the comparison is at matched budget, which is exactly the idea's cheapest
    probe.
  - The 0.469-group loss (-0.0245) is about 100x the last-epoch increment.
  - Caveat: the lattice starts slower (epoch 1 0.281 vs 0.371) and overtakes only from epoch 5. A longer
    schedule might favour it more than the parent. That is untested and would need a matched 16-epoch pair for
    both arms. It is not a reason to keep this node.
- Interpretation (hypothesis, not measured):
  - The all-rows gain coexists with within-group drops in 3 of 4 groups. The global WP pools across groups, so the
    gain likely comes from between-group calibration (a one-hot P(g) puts each group's prediction in its own tick
    scale and level) and from the 0.657 group, not from better within-group ranking.
  - The f* means are strongly negative (-0.61/-0.63), consistent with this.

## Caveats and follow-ups for the orchestrator
1. preds/search_ep.npy (same weights, E_P decode) is unscored. If bin/score can score an extra preds file, scoring
   it would split the decode effect from the head effect on search. On internal val, f* beats E_P by +0.021 (L-2).
2. The joint (s, delta) lattice and the "head + MSE regulariser" variant remain untested. A revival should be a new
   idea id, not a retry of sig-1.
3. The +11.6 us/row cost (sig-1 estimated +2) matters for any later head-heavy design (L-3).

Lessons: L-2, L-3, L-4.
