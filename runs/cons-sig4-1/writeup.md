# cons-sig4-1: sig-4 run 1, pre-whitened innovation inputs + exact event bits

Parent: baseline-gru-v2-s2 (2x128 GRU, raw 112 features, MSE, 8 epochs, seed 2). Operator: mutation. Arm: conservative.
Commit 6a73f0a on exp/cons-sig4-1. config_hash 9b577b43469b. The only config change is `"model": "gru_innov"`.

## What changed and why
The GRU input grows from 112 to 227 per row: [raw x (112) | innovations e (112) | 3 event bits].
- Innovation: `e_j = clip((x_t - phi_j x_{t-1} - c_j) / sigma_j, -5, 5)`, with `e = 0` on the first row of a sequence.
  `(phi_j, c_j, sigma_j)` is a pooled AR(1) fit with intercept per column. It uses 512 random training sequences
  (10.2M row pairs) from the fit's train_idx, so internal-val, search and vault data are excluded. I added the
  intercept `c_j` to the brief's formula. Without it, columns with phi << 1 and a non-zero mean get a constant
  offset in e. With c = 0 the formula reduces to the brief's.
  Fitted values (median [min, max]):
  - i0 p: phi 0.87 [0.61, 0.93], sigma 0.061
  - i1 p: phi 0.93, sigma 0.053
  - i0/i1 v: phi 0.93 / 0.95, sigma 0.25 / 0.22
  - dp: phi 0.10 / 0.23
  - dv: phi -0.13 / -0.06 (white-noise-like)
  - a0..a7: phi 0.47, -0.43, 0.993, 0.999, 0.41, 0.68, 0.57, 0.59, sigma(a2) 0.119, sigma(a3) 0.042
- Event bits use exact float inequality against the previous row and are 0 on the first row:
  1. i0 price vector changed: any of cols 0-21 (i0 p0-p21).
  2. i1 price vector changed: any of cols 52-73 (i1 p0-p21).
  3. i0 trade group changed: any of cols 44-51 (i0 dp0-dp3, dv0-dv3).
- Training and batched prediction compute the front-end in torch inside the model (src/models/gru_innov.py).
  phi, c and 1/sigma are buffers in model.pt. The previous row and a "seen" flag are explicit states, so the
  forward pass stays causal and can be chunked.
- The submission (src/solution_innov.py, which becomes submission/solution.py) runs the same front-end row by row
  in numpy. The constants are in submission/input_constants.json (float32-exact) and the previous row resets at
  every new seq_ix. model.onnx holds only the GRU core, which takes the 227-vector.
- Everything else is identical to the parent: 2x128 GRU, MSE, lr 1e-3 OneCycle, batch 32, 8 epochs, seed 2,
  256 internal-val sequences, fp32 prediction (L-1).

## Zero-cost precheck: a2/a3 deconvolved driver (not added)
Script: scripts/explore/sig4_precheck.py. Output: logs/precheck.json.
- Rows 99+ of the 256 internal-val train sequences. The GRU predictions on these sequences come from
  runs/anomaly (baseline-gru-v2-s0 held-out; the idx was asserted equal to our val split).
- AR(1) lambda: a2 0.9929, a3 0.9991.
- Driver: `z = (x_t - lambda x_{t-1}) / (1 - lambda)`, optionally smoothed with a causal EMA, alpha in {1, 0.3, 0.1, 0.03}.

Incremental R^2 over the [1, a2, a3] levels (pooled OLS). The second column is the base R^2 of the levels alone.

| target | base R^2 (levels) | + drivers a=1 | a=0.3 | a=0.1 | a=0.03 | + abs(innov) |
|---|---|---|---|---|---|---|
| \|t\| | 0.0129 | 0.00002 | 0.00009 | 0.00017 | 0.00035 | 0.00053 |
| \|GRU residual\| | 0.0212 | 0.00028 | 0.00086 | 0.00156 | 0.00262 | 0.00062 |
| signed residual t0 | 0.00002 | 0.0 | 0.0 | 0.0 | 0.0 | 0.00001 |
| signed residual t1 | 0.00001 | 0.0 | 0.0 | 0.0 | 0.0 | 0.00001 |

Raw correlation with |t|, pooled:
- Levels: a3 0.113, a2 0.096.
- Drivers: a3 0.007-0.036, a2 0.004-0.052, depending on smoothing.

Correlation with the signed GRU residual: |r| < 0.005 for every driver variant.

Decision: the driver does not add clear information. The unsmoothed driver is an exact linear combination of
x and e (z = x + lambda/(1-lambda) (x - x_prev)), so run 1 already gives the GRU this information. The only
non-trivial gain is +0.0026 R^2 on |residual|, at alpha = 0.03. That is a slow EMA the GRU can form itself, and it
carries no signed information. So I did not add the 2 driver inputs. The idea's "Run 2" is therefore not supported.

## Probe
`probe` (64 seqs, 1 epoch): ran end to end, val_wp 0.017 (smoke test only).
tests/test_gru_innov.py:
- torch front-end vs numpy reference: max diff 0.0.
- chunked forward with carried state vs one pass: 0.0.
- exported submission (numpy front-end + ONNX core) row by row over 2 sequences, with reset, vs torch: 1.2e-7.

## Training curve (internal val WP, 256 train seqs; parent baseline-gru-v2-s2 in brackets)
| epoch | loss | val_wp |
|---|---|---|
| 1 | 0.7235 | 0.3820 (0.3714) |
| 2 | 0.6877 | 0.4052 (0.3943) |
| 3 | 0.6813 | 0.4102 (0.3986) |
| 4 | 0.6770 | 0.4127 (0.4024) |
| 5 | 0.6722 | 0.4166 (0.4054) |
| 6 | 0.6700 | 0.4153 (0.4053) |
| 7 | 0.6692 | **0.4173** (0.4060) |
| 8 | 0.6686 | 0.4171 (0.4062) |

- Best epoch 7, whose weights are kept. These are internal monitor numbers only, not scores.
- Training loss is lower at every epoch, by 0.008 at the end.

## Runtime
- Fit: 418 s (48 s/epoch, against the parent's 46 s/epoch on the same GPU).
- Prediction: search 9 s, vault 9 s.
- Self-check (infer image, search seq 0, 1 thread): **45.6 us/row** (parent 33.2 us/row in the same session).
  Deterministic: true. Submission size 0.94 MB.

## Surprises / notes
- My first export put the front-end inside the ONNX graph: about 13 extra elementwise nodes and two extra states.
  That cost 55.7 us/row, and a lean single-row graph still cost 51.7 us/row. ORT's per-node overhead is about
  1.3 us. The numpy front-end costs about 12 us over the parent, and part of that is the larger first-layer GRU
  input (the ORT profile shows about +2.7 us).
  Lesson candidate: keep cheap per-row feature engineering in numpy, outside ORT.
- About 20% of rows are i0 price changes and sigma for the p columns is small (0.02-0.2), so price innovations
  probably often hit the +/-5 clip on change rows (I did not measure this). If so, they act partly like signed
  change flags.
- Deviation from the brief formula: the AR(1) intercept c_j (explained above).
