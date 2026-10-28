# Review: agg-hft2-1 (hft-2, supervised move decoder + decoded event-time path features, aggressive_rewrite)

Reviewer verdict: **accept_with_caveat**. The audit is clean:
- Labels are used only to fit two frozen feature maps (decoder MLP, imbalance ridge). Both are fitted on train
  sequences only, and the internal val, search and vault are excluded.
- Inference features are functions of rows <= t only.
- No label paths are referenced. Parity is 9.3e-6, the run is deterministic, 51.7 us/row, 1.19 MB.

The stage-2 kill criterion is **met**: +0.0009 on search, below +0.005, and internal val -0.0005. The idea's premise
is falsified by the implementer's own probe (L-12). Caveats:
1. Both feature maps are fitted in-sample on 500 of the GRU's own training sequences (stacking without
   out-of-fold). This is harmless here, since train and held-out sign accuracy agree, but it should not be
   copied.
2. The numpy softmax has no max-subtraction or denominator guard.
3. The inference-path files (hft2_engine.py, solution_hft2.py) were edited after the training launch. The
   scorer parity covers this.
4. +7 us/row on search and +10 on vault for no gain.
5. One seed.

Lessons: L-11, L-12 (new); L-4 and L-8 updated. Also cited: L-7, L-9, L-10.

Parent: xo-gm1-sig4-1 (6a73f0a; gru_innov, 227 inputs, wmse, seed 2) = current best (0.43883, 3-seed mean
0.4368). Run: fad9b18 on exp/agg-hft2-1 (wt/agg-hft2-1, HEAD = git_ref, clean).

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | Pass for stage 1, and stage 2 (RLS) was not attempted. Config = parent + `model: gru_hft2`, `dec_seqs: 500`, `dec_epochs: 4`. src/ diff 6a73f0a..fad9b18 adds src/hft2.py, src/hft2_engine.py, src/models/gru_hft2.py, src/solution_hft2.py, a registry entry and 3 lines in src/train.py. The decoder MLP maps [z_s, z_{s-1}, z_s - z_{s-1}] (52 own columns per instrument) to a move class clip(dk1-dk0, +-4) and a spread class clip(dk0+dk1, +-2). The same decoder is applied to i1. 13 path features (mom1-16, rv16, ac16, sp1, sp16, i1_since, i1_mom4, zt, micro) are concatenated to the parent's 227 inputs (240). This is what hft-2 describes, minus stage 2. |
| src/train.py change | Pass. `kw = {"Y": y, "log": log} if getattr(model, "needs_labels", False) else {}`. Here `y` is the train-label memmap that `fit` already receives for the loss, and `fit_constants(X, train_idx, **kw)` reads it only at `train_idx`. In stage_fit, train_idx = all train seqs minus the first 256 fold-0 seqs (split_indices unchanged). In stage_oof, `fit` gets the fold's `rest`, so the decoder would be refit per fold, which is correct. Other models are unaffected (needs_labels absent, so kw = {}). |
| Label use: decoder | Pass with caveat. HftGRU.fit_constants draws 500 seqs from `idx` (train_idx, rng seed 17), builds labels from Y[s] only (tick unit u = min nonzero \|t\| of that sequence, dk = k[s] - k[s-1]), trains 4 epochs, then sets requires_grad False. The normalisation mean/std comes from the same 500 train seqs. At inference the decoder sees only x[s-1], x[s]. The labels reach inference only through the frozen weights, so this is a legal fitted feature map. **Caveat:** the 500 decoder seqs are also GRU training seqs, so on them the decoded moves are in-sample. The in-sample train sign accuracy (0.9940) equals the held-out probe accuracy (0.9947), so there is no measurable optimism here. For future label-fitted feature maps, fit on folds disjoint from the downstream training rows, or use OOF. |
| Label use: imbalance proxy zt | Pass. Ridge (lambda = 1e-2 n) of (dk1-dk0)/2 at event row s on x[s-1], on the same 500 train seqs, frozen as buffers zw, zb. At inference zt = zw . x_t + zb, from the current row only. The target contains the future-price term, but only through 113 fitted coefficients. In-sample corr 0.17. |
| Causality, torch path | Pass. `prev` = x shifted by one, with row 0 = itself, so ev[:, 0] = False. `_to_event_space` scatters event values to their running count e (non-events go to the dropped slot T+1), cumsums in event space, and gathers at e0(t) = number of events <= t. `_win` uses differences CS[e] - CS[e-n], all <= t. i1_since uses R1 at the last i0 event <= t. beta uses zprev = z_{t-1} and decoded moves <= t. The GRU is unidirectional. There is no per-sequence normalisation. |
| Causality, solution path | Pass. The per-row numpy front-end reproduces the torch path: decoder only on i0/i1 price-change rows from [x \| prev \| 1], engine step_event, then zt and beta*zt, and zprev = zt after use. All state resets on a seq_ix change. seq_ix is used only for that reset, as in the parent. submission/solution.py and hft2_engine.py are byte-identical to `git show fad9b18:src/solution_hft2.py` and `:src/hft2_engine.py` (diff, checked by the reviewer). tests/test_gru_hft2.py: engine vs torch diff 0, solution features vs torch 1.7e-6, ONNX row-by-row vs torch 1.5e-7 ("ALL OK" x3). |
| Numerical robustness (minor) | `_Decoder` computes exp(min(o, 80)) with no max-subtraction. If all 9 move logits (or all 5 spread logits) fall below about -87, then b = 0 and m0 = 0/0 = NaN, which would poison the GRU state for the rest of the sequence. Unlikely (max logit 46, near-deterministic classes) and not seen in parity or the scored rows. Any reuse should subtract the max or guard the denominator. |
| Label access | Pass. The diff (src/, tests/, scripts/) has no secure-dir, sealed, eval/, data/splits/, search_y or vault_y references. The probe scripts use train folds only: fit on folds 1-4, evaluate on 200 of the first 256 fold-0 seqs. launch.log shows run_solution.py on search/vault features for timing and parity only. |
| Scorer and constraints | Pass. score.json is present with constraints_ok=true. Parity 9.3e-6 (search, 4 seqs) and 8.3e-6 (vault, 4 seqs, own check). Deterministic. **51.7 us/row** (projected 2039 s). The implementer's vault rows give 58.1 us/row (about 2290 s), still under 2700 s but with less headroom than the parent (about 45). Artifact 1.19 MB, peak 142 MB. |
| Provenance | Pass with caveat. The config_hash 542ce023cd2f matches in train.log and train_meta.json. The worktree is clean at fad9b18. Training-path files (hft2.py 11:55, gru_hft2.py 11:58, train.py 11:54) predate the launch (12:00:53). hft2_engine.py and solution_hft2.py were edited at 12:02:43 during training (timing work, L-8). hft2.py imports the engine's constants at launch, so a changed constant would break parity. Parity of 9.3e-6 between the batched preds and the shipped row-by-row path, plus the 12:02:52 test rerun (engine vs torch diff 0), confirm consistency. |
| Significance | vs parent: search 0.43978 vs 0.43883, **+0.0009 = 0.83 noise_std**, paired chain CI [-0.0022, +0.0041] (sd 0.0016), not significant. Masked 0.55750 vs 0.55664, +0.0009. Per unit: +0.006 / -0.003 / +0.003 / -0.0015. Internal val best 0.43525 (epoch 7) vs 0.43575 (epoch 5), -0.0005. Train loss is equal to the parent's (1.3321 vs 1.3305 at epoch 8), so the features add nothing even in-sample. The search difference is well inside the seed sd of a 2-model gain on this trunk (0.0033, L-9). |

## Kill criterion: met
hft-2's kill criteria:
- Stage 1: decoder AUC < 0.70. Passed: AUC 0.996.
- Stage 2: path features add < +0.005 to search WP. **Met**: +0.0009, with masked +0.0009 and internal val
  -0.0005.
- The RLS stage was never reached.

The run is valid, but the idea is dead. The +0.0009 does not justify +7 to +10 us/row.

## Why it failed (the premise)
The implementer's probes (runs/agg-hft2-1/logs/probe_decoder*.json) show that the premise is false:
- The relative encoding does not hide move direction. A logistic regression on the 52 code differences alone gets
  AUC 0.9963, matching the MLP (0.9962).
- The parent's innovation inputs are scaled first differences of the same columns (L-7), so the GRU already
  received each move linearly.
- The decoded path correlates with the "oracle" path (corr 0.69 for mom4), yet has |corr| < 0.08 with d and
  <= 0.04 with its 50-step future change.
- The oracle's strong correlation with d (-0.43 / -0.67) is an accounting identity: summed dk1 - dk0 = -2 x the
  change of d over the window. The informative part of a target change is the unobservable future-price term.

Recorded as **L-12**.

## Comparison with the current best (the comparative lesson)
This is the third event-time idea at about 0 (sig-2 +0.0003, sig-3 +0.0007, hft-2 +0.0009). It is also the only
one tested on top of the innovation model, which is the current best. Recorded as **L-11**.

## Recommendation
- Close hft-2. Do not carry gru_hft2 forward: it is within noise of the parent and slower. When candidates are
  within noise, the protocol prefers the faster one.
- Reusable parts: the folded-decoder trick (normalisation and [a, b, a-b] folded into one matmul) and the
  event-space cumsum/gather pattern, both tested to exact parity.
- Stage 2 (RLS recalibration from decoded pseudo-labels) has no basis now. The decoded path does not track the
  future-price term, so its pseudo-labels could not track t.
