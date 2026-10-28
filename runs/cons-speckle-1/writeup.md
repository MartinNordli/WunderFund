# cons-speckle-1: adj-3 speckled input masking + column dropout (training only)

Parent: xo-gm1-sig4-1 (gru_innov 2x128, wmse, seed 2, 8 epochs). Code base: acdd9be (exp/speed-1, fast
inference export). Commit 41d0295. Mutation, conservative arm.

## What changed
`src/models/gru_innov.py` only (+ `tests/test_input_mask.py`). When the model is in train mode and any of the
new config keys is > 0, the assembled 227-vector input (after the innovations and event bits are computed from
the clean x) is multiplied by a keep-mask on its first 224 columns (x 112 | e 112). The 3 event bits are never
masked. No rescaling.
- `speckle_p` 0.15: each x/e element is zeroed independently per row and per element.
- `col_drop_p` 0.05: each of the 224 columns is zeroed for the whole sequence. window=None, so one batch row is
  one whole sequence.
- `i1vol_drop_p` 0.1: the i1-volume block is zeroed as a unit for the whole sequence, x and e together. The block
  is i1_v0..i1_v21, columns 74-95 (data/dev/meta.json order) and 186-207 in e. I left the i1 trade volumes
  i1_dv0-3 out: the brief says "volume block", and I-18 is about the v columns.
- Masks are drawn from their own torch.Generator (seed + 7919), so the global RNG, init, and data order (numpy,
  seed 2) are the same as the parent.
- Eval/predict/export are unchanged: same lean ONNX core, same solution_innov_fast.py, and the mask code is not
  in the exported graph. Configs without the keys behave exactly as before.

## Checks
- tests/test_input_mask.py: the overall zero fraction is 0.206 (expected 0.208). Event bits are untouched.
  Dead-column fraction is 0.048, and the i1-vol block is dropped in 0.093 of sequences. The eval forward is
  identical to an unmasked model; the train forward differs.
- tests/test_gru_innov.py: the front-end matches numpy exactly, and ONNX vs torch differs by at most 1.8e-7.
- Probe (64 seqs, 1 epoch) ran fine.

## Training curve (internal val, 256 fold-0 train seqs; parent in brackets)
| epoch | train loss (masked inputs) | val_wp | parent val_wp |
|---|---|---|---|
| 1 | 1.5223 | 0.40051 | 0.40690 |
| 2 | 1.4175 | 0.41875 | 0.42298 |
| 3 | 1.3996 | 0.42615 | 0.42919 |
| 4 | 1.3889 | 0.43058 | 0.43362 |
| 5 | 1.3771 | 0.43343 | **0.43575** |
| 6 | 1.3719 | 0.43348 | 0.43441 |
| 7 | 1.3701 | **0.43648** | 0.43445 |
| 8 | 1.3671 | 0.43647 | 0.43318 |

- The best epoch is 7, so the kept checkpoint is epoch 7. The val peak moved from 5 to 7 and the curve stays
  flat through 8, with no decline. That fits the regularisation hypothesis.
- The best-epoch val is +0.0007 over the parent's best. That is within the internal-val noise (seq-bootstrap sd
  about 0.001; L-4, L-15), so it says nothing about search.
- The masked model trails the parent at every epoch up to 6 and only passes it at 7-8, when the LR has annealed.
- Train loss is higher than the parent's (1.367 vs 1.330 at epoch 8), as expected with corrupted inputs.

## Prediction shift vs parent (search, rows 99+, no labels)
- t0: rms diff 0.137 (parent rms 0.727), corr 0.971. t1: rms diff 0.138 (parent rms 0.658), corr 0.971.
- The function moved much more than in the EMA/ep6 nulls (L-16 rms 0.009), so a real score difference in either
  direction can be resolved.
- Script: logs/pred_shift.py.

## Runtime
- fit_s 420 (parent 415). Epochs take 48.2 s vs 47.3 s; masking costs about 2%.
- Batched predict: search 6 s, vault 10 s.
- Self-check (infer image, search seq 0, determinism on): 30.6 us/row, deterministic, peak RSS 107 MB, no errors.
  The parent scored 49.8 us/row through the scorer on older inference code. This run uses the speed-1 fast path
  and the same graph size, so inference cost equals the parent's under the fast path.
- Artifact 0.95 MB.

## Notes / surprises
- Search preds have 1070 sequences (shape from data/dev/search_X), not the 1061 in CLAUDE.md. This is unchanged
  code; the parent's preds have the same shape.
- Kill-criterion status: the val-peak part is already not met (peak at 7 > 6), so the kill depends only on the
  search/masked gain from the scorer.
- If this is kept: the peak at 7 with a flat tail suggests the masking would also tolerate 8+ epochs or a
  slightly higher p (the idea also lists p 0.25). That is untested here.
