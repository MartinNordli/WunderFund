# agg-hft2-1: supervised move decoder + event-time path features (idea hft-2, stage 1 only)

Parent: xo-gm1-sig4-1 (2x128 GRU, 227 inputs = raw + AR(1) innovations + 3 event bits, wmse, seed 2, 8 epochs).
Operator: mutation. Arm: aggressive_rewrite. Stage 2 (RLS pseudo-label recalibration) was not attempted.

## What changed
- `src/hft2.py` (torch) and `src/hft2_engine.py` (numpy-only, shipped in the submission).
  - Move decoder: an MLP 156 -> 128 -> 64 -> (9 + 5) on an instrument's price-change transitions. The input is
    [z_s, z_{s-1}, z_s - z_{s-1}], with z = the instrument's own 52 columns (p0-21, v0-21, dp0-3, dv0-3), so it
    uses rows s-1 and s only.
  - Labels (train only): k = t/u (u = the sequence's tick unit, min nonzero |t|), dk = k[s] - k[s-1] on i0
    price-change rows. The move class is clip(dk1 - dk0, +-4) and the spread class is clip(dk0 + dk1, +-2).
  - Decoded move = E[move class]/2 (soft, so it is continuous and parity-safe). Spread change = E[spread class].
  - The same decoder is applied to i1 transitions (shared encoding, I-10).
- 13 event-time path features (definitions in `src/hft2_engine.py`):
  - mom1/2/4/8/16: sum of the last n decoded i0 moves / sqrt(n).
  - rv16 (realized vol in ticks), ac16 (lag-1 autocovariance of moves / their energy, the bounce measure).
  - sp1, sp16: decoded spread changes.
  - i1_since: decoded i1 moves since the last i0 move (lead-lag), clipped +-10. i1_mom4.
  - zt: imbalance proxy, ridge of the next true i0 move on x at the row before an event, fitted on train.
  - micro = beta_seq * zt: an online Stoikov-style adjustment, where beta is a causal per-sequence ridge slope
    of decoded i0 moves on z of the preceding row, updated at every i0 event.
- `src/models/gru_hft2.py`: the parent's InnovGRU with GRU input 227 + 13 = 240.
  - `fit_constants` fits the AR(1) constants (unchanged), then the decoder (500 train sequences, never the
    internal val, 4 epochs on the GPU), then the z ridge. Both are frozen during GRU training.
  - In training and batched prediction, the torch front-end decodes event rows and integrates them with
    scatter/cumsum/gather in event space (float64).
- `src/train.py`: passes Y to fit_constants for models with `needs_labels` (3-line diff).
- `src/solution_hft2.py`: the parent's numpy front-end plus the folded decoder and the path engine.
  - Normalisation, column selection, the [a, b, a-b] layout and the biases are folded into a 128x225 matrix on
    a [x | prev | 1] buffer. Both softmax expectations come from one 4x14 matmul.
  - The decoder runs only on rows where the i0 or i1 price vector changed.
  - Non-event rows only write zt and micro.
- Tests: `tests/test_gru_hft2.py`. Engine vs torch: max diff 0. Solution path features vs torch: 1.7e-6.
  Exported ONNX row by row vs torch: 1.5e-7.

## Stage-1 probe (CPU, `scripts/hft2_probe.py`, logs/probe_decoder.json)
Setup: decoder fit on 500 train sequences from folds 1-4 (2.07M i0 price-change events). Evaluation on 200
held-out fold-0 sequences (801k events; 57.6% have dk1 != dk0).
- Label structure:
  - dk1 - dk0 is 0 on 43%, +-1 on 21.6% each side, +-2 on 1.6%, and +-4..6 on about 5% (spread-crossing jumps).
  - dk0 + dk1 is 0 on 46%, +1 on 26% and -1 on 20%.
  - So dk1 - dk0 is mostly +-1, not +-2 as the idea assumed. In tick units the move is often half a tick, as in
    a spread change on one side.
- **Decoder AUC vs sign(dk1 - dk0): 0.9962. Sign accuracy 99.47%.** The kill line was 0.70, so stage 1 passes.
  - Corr with the clipped move 0.83, and 0.63 with the unclipped move. Corr with the spread change 0.915.
  - A LightGBM reference on the same inputs reaches AUC 0.9996.
- **The move sign is linearly readable** (`scripts/hft2_probe3.py`):
  - A logistic regression on the 52 code differences alone gets AUC 0.9963.
  - On [cur, prev, diff] it gets AUC 0.9990 (sign accuracy 99.66%).
  - So the relative encoding does not hide the direction of a move. The parent's innovation inputs (scaled
    first differences) already carry each move to the GRU.
- **Decoded event-time momentum vs d** (within-sequence, rows 99+; also `scripts/hft2_probe2.py`):
  - dec_mom4: mean per-sequence corr -0.005, pooled demeaned +0.046. dec_mom16: +0.002 / +0.074.
    dec_mom1: -0.027 / +0.001.
  - Vs the 50-step future change of d: dec_mom4 -0.03, dec_mom16 -0.04.
  - The "oracle" momentum from true dk moves correlates -0.43 (mom4) and -0.67 (mom16) with d. That is
    mechanical, not a benchmark: the sum of dk1 - dk0 over the last n events equals minus twice the change of d
    over that window, so it contains the current label.
  - Decoded and oracle momentum agree (corr 0.69 for mom4). The part of the oracle that tracks d is therefore the
    future-price term of the target change, which no causal decoder can see.
  - Conclusion: the decoded path is near-perfectly recovered, but on its own it carries almost no linear
    information about d.

## GRU training (GPU 1, internal val = first 256 fold-0 train sequences)
Config: the parent's config plus `model: gru_hft2, dec_seqs: 500, dec_epochs: 4` (config_hash 542ce023cd2f).
The decoder fit used 2.20M events (train sign accuracy 99.4%, max logit 46). The z proxy reaches in-sample
corr 0.17 with the next true move.

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| this run val_wp | 0.4078 | 0.4231 | 0.4276 | 0.4321 | 0.4339 | 0.4337 | **0.4353** | 0.4344 |
| parent val_wp   | 0.4069 | 0.4230 | 0.4292 | 0.4336 | **0.4358** | 0.4344 | 0.4345 | 0.4332 |

- Best: 0.43525 at epoch 7, against the parent's 0.43575 at epoch 5, so -0.0005 at the best epoch.
- Per epoch the differences run from -0.0019 to +0.0012. That is within the seed noise of this trunk (seed sd of a
  2-model diff is about 0.003, L-9).
- Internal val shows no gain from the path features. The peak moves later (epoch 7 vs 5), which may mean slightly
  less overfitting, but one seed cannot show that.
- Train loss is about the same as the parent's (1.3321 vs 1.3305 at epoch 8). Fit time 438 s (parent 415 s).
- The stage-2 kill criterion (search gain < 0.005) is for the orchestrator to evaluate with the frozen scorer.
  Stage 2 (RLS) was skipped, since stage 1 does not "clearly work" in the sense the brief meant.

## Runtime
- Row-by-row parity with the batched fp32 GPU preds on vault rows 275/1432/1553/1802: max abs diff 8.3e-6.
- Measured in the competition image (eval/run_solution.py):
  - Selfcheck, search seq 0: **53.0 us/row**, deterministic.
  - The scorer's 4 vault rows: 58.1 us/row. The parent's check on the same rows was 49.8.
- Warm in-process A/B against the parent (`scripts/hft2_ab_timing.py`, same process, interleaved):
  - search (7 seqs): 49.4 vs 43.8 us/row (+5.7).
  - vault (4 seqs): 53.7 vs 43.3 us/row (+10.5).
  - The ONNX core alone costs +0.5 us (240 vs 227 inputs).
- Projected test runtime at the vault-like ~58 us/row is about 2290 s, under the 2700 s budget. Submission dir
  about 1.9 MB.
- Cost structure (`scripts/hft2_timing.py`, `scripts/hft2_microbench.py`):
  - One decoder call costs about 7.5-9 us. Shrinking the MLP from 128/64 to 32/16 saves only about 2 us,
    because numpy calls cost about 0.75-1.3 us each (L-8).
  - The engine's event update costs about 3-4 us.
  - Both run only on event rows. The i0+i1 price-change rate is about 30% of rows on search and higher on vault,
    so the overhead scales with book activity: +5.7 us on search, +10.5 on vault.
  - First version: +11 us/row on search (harness). Folding the decoder (one 128x225 matmul on [x | prev | 1]),
    reading out both heads with one 4x14 matmul plus `tolist`, and writing the engine's features with one slice
    assignment brought it to the numbers above.

## Surprises
- **The relative encoding does not hide move direction.** The sign of the i0 move is linearly readable from the
  code differences (logistic AUC 0.996 on the differences alone, 0.999 with levels). The idea's premise ("whether
  a price event moved up or down cannot be read directly") is false. The parent's innovation inputs already give
  the GRU each move, which probably explains part of L-7's gain.
- dk1 - dk0 is mostly +-1 (43% zero, 43% +-1, 3% +-2, about 5% +-4..6), not the +-2 that "twice the tick move"
  predicts. Together with dk0 + dk1 = +-1 on 46% of events, most price events are one-sided quote changes (a
  half-tick mid move), not full shifts of both quotes.
- The "oracle" event-time momentum built from true target changes correlates strongly with d (-0.43 / -0.67), but
  this is an accounting identity: it equals minus twice the change of d over the window. The decoded path matches
  the oracle path (corr 0.69 for mom4), yet carries almost no linear information about d (|corr| < 0.08) or its
  50-step future change. The informative part of the target change is the unobservable future-price term.
- Vault timing is about 2x more sensitive to event-driven front-ends than search, because its book is more active
  (data card). Any event-gated feature should be timed on vault rows, not only on search.

## Files
- Probe scripts: `scripts/hft2_probe.py` (stage-1 decoder AUC and momentum), `scripts/hft2_probe2.py` (decoded vs
  oracle path), `scripts/hft2_probe3.py` (linear readability).
- Timing scripts: `scripts/hft2_timing.py`, `scripts/hft2_ab_timing.py`, `scripts/hft2_microbench.py`.
- Parity script: `scripts/hft2_parity.py`.
- Logs: `logs/probe_decoder*.json`, `logs/train.log`, `logs/selfcheck.json`, `logs/rowbyrow_vault.json`,
  `logs/parity_vault.json`. `probe/` holds the 64-sequence smoke run (config and timing jsons only; its preds, ckpt and submission were
  deleted).
