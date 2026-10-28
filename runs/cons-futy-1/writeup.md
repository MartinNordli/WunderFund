# cons-futy-1: multi-horizon future-target auxiliary heads (b-futy, family D1)

Parent: cons-ep6-1 (gru_innov 2x128, wmse, seed 2, 6 epochs). Code base: exp/speed-1 (acdd9be, fast lean
inference export). Commit: bdfc73e. Arm: conservative, operator: mutation.

## What changed and why
- L-12: a label-derived auxiliary can only help if it targets the future-price component. Future-shifted
  targets do that.
- `InnovGRU` gets a training-only `aux_head = Linear(128, 8)` on the layer-2 GRU output sequence. Columns 2k..2k+1
  predict clip(y[s+h_k]) for (t0, t1) at h in {25, 50, 100, 200}.
  - It is built after the GRU, so the main path's initialisation and torch RNG stream match the parent.
  - The data order (BatchLoader's own numpy RNG, seed 2) is unchanged.
- `StackedGRU.encode()` splits the existing forward into the hidden sequence plus `reg_head`. The forward graph and
  the ONNX export are unchanged.
- Loss = wmse(main) + 0.5 * mean over h of wmse(aux_h[s], y[s+h]). Each aux term uses its own |clip y[s+h]| weights
  through the existing `loss_fn`.
  - Rows with s + h > 19999 are dropped (aux[:, :T-h] is paired with y[:, h:]).
  - NaN targets carry zero weight, as before.
  - Only the main head keeps the warm-up mask (s >= 99), as the brief specifies. The aux source rows s start at 0.
  - Gradient clipping (1.0) applies to the joint gradient.
- Config adds `"aux_horizons": [25, 50, 100, 200], "aux_weight": 0.5`. With no `aux_horizons` the code path is
  byte-for-byte the parent's.
- The schedule (6 epochs, OneCycle) and the best-val-epoch rule are the same as cons-ep6-1. The final epoch 6 was
  selected.
- Export: StepWrapper only runs `model.gru`, so the aux head is not exported. The lean graph is GRU, GRU, MatMul, Add,
  with Wh 128x2. model.onnx is 947,906 bytes, the same size as speed-1's lean core. solution.py is
  src/solution_innov_fast.py unchanged.

## Probe
- `probe` (64 seqs, 1 epoch): ran cleanly in 7 s. The four aux terms are logged per epoch.

## Training curve (internal val = 256 fold-0 train seqs, true main labels, main head)
| epoch | val_wp | parent cons-ep6-1 val_wp | loss_main | parent loss | aux loss h=25/50/100/200 |
|---|---|---|---|---|---|
| 1 | 0.40551 | 0.40683 | 1.5002 | 1.4983 | 1.608 / 1.626 / 1.631 / 1.654 |
| 2 | 0.42351 | 0.42341 | 1.3978 | 1.3964 | 1.543 / 1.569 / 1.587 / 1.598 |
| 3 | 0.42847 | 0.42951 | 1.3783 | 1.3773 | 1.531 / 1.559 / 1.579 / 1.593 |
| 4 | 0.43319 | 0.43439 | 1.3656 | 1.3646 | 1.522 / 1.551 / 1.572 / 1.588 |
| 5 | 0.43500 | 0.43543 | 1.3506 | 1.3504 | 1.509 / 1.538 / 1.561 / 1.578 |
| 6 | 0.43564 | 0.43598 | 1.3453 | 1.3460 | 1.505 / 1.535 / 1.558 / 1.576 |

- Internal val at the selected epoch 6: 0.43564 vs 0.43598, so -0.0003. That is well inside internal-val noise
  (seq-bootstrap sd ~0.001, L-15). Internal val is a weak proxy (L-15/L-16), so the scorer's search and masked
  numbers decide.
- The main train loss tracks the parent within +-0.002 every epoch, ending 0.0007 lower.
- The aux losses are higher than the main loss and fall with training. Longer horizons are less predictable
  (1.505 at h=25 vs 1.576 at h=200), as expected. The losses are weighted MSE on different weight sets, so they are
  not directly comparable to the main loss.

## Runtime
- Training: fit_s 321 s (parent 320 s). The 8-output head adds about 1% per epoch (48.5 s vs 47.8 s).
  Prediction for search and vault took 16 s.
- Inference self-check (infer image, search, 1 seq, determinism on): 30.8 us/row, deterministic=true, no errors,
  peak RSS 109 MB.
  - This is the speed-1 fast path. The parent cons-ep6-1 was scored on the old 45.6 us/row solution, so this run's
    timing is not comparable to the parent's.
  - 30.8 us/row is well under the ~49 us/row budget (L-14 correction).
- Artifact about 0.95 MB.

## Surprises / notes
- The internal-val curve is almost a copy of the parent's (same seed and batch order): it is slightly below at
  epochs 1, 3 and 4, and level at epochs 2, 5 and 6. So far the aux task has not changed the main function much.
  The scorer has to say whether the search/masked split differs.
- Not done: parity is checked by the scorer, and no OOF predictions were made (not requested).
