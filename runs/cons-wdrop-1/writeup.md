# cons-wdrop-1: recurrent DropConnect + locked inter-layer dropout (adj-5)

Parent: xo-gm1-sig4-1 (gru_innov 2x128, wmse, seed 2, 8 epochs). Arm: conservative, mutation.
Code base: exp/speed-1 (acdd9be), commit c146ef7. config_hash 5368e5cd5515.

## What changed
- `src/models/gru.py`: `StackedGRU` takes `weight_drop` and `locked_drop`. Both default to 0, so the
  other models are unchanged.
  - Weight-drop: in training mode each `GRUBlock` calls `torch._VF.gru` (the same cuDNN kernel that
    nn.GRU uses) with `F.dropout(weight_hh_l0, p)` swapped in for R. That gives one Bernoulli(1-p)
    mask per forward call, which is one mask per minibatch, scaled by 1/(1-p). It applies to both
    layers. The mask is element-wise on R (DropConnect). Gradients reach the original parameter
    through the dropout op.
  - Locked dropout: one (B,1,H) Bernoulli(0.9)/0.9 mask on the layer-1 output, held constant over
    all 20k steps and applied before layer 2. Training only.
  - In eval mode the plain `nn.GRU` path runs. Export (`model.eval()`), the lean ONNX core and
    solution.py are therefore unchanged in structure.
- `src/models/gru_innov.py`: passes `weight_drop` and `locked_drop` from the config through to the
  model.
- config: `weight_drop: 0.25`, `locked_drop: 0.1`. Everything else matches the parent: seed 2,
  8 epochs, OneCycle, best internal-val epoch.
- Batch order is unchanged. The BatchLoader uses its own numpy RNG seeded with cfg seed, and the
  dropout masks draw from the torch CUDA RNG. Weight init is identical because set_seed runs before
  build and nothing else draws in between.

## Probe
The `probe` stage (64 seqs, 1 epoch) ran fine. cuDNN warns once per call that the weights are "not
part of single contiguous chunk", because the substituted weights get compacted every call. The
weights are tiny, so this has no measurable cost (see timing below).

## Training curve (internal val, 256 fold-0 seqs; a weak proxy, L-15)
| epoch | loss | val_wp | parent val_wp |
|---|---|---|---|
| 1 | 1.5172 | 0.39995 | 0.40690 |
| 2 | 1.4086 | 0.41923 | 0.42298 |
| 3 | 1.3894 | 0.42571 | 0.42919 |
| 4 | 1.3790 | 0.43022 | 0.43362 |
| 5 | 1.3669 | 0.43365 | **0.43575** |
| 6 | 1.3611 | 0.43360 | 0.43441 |
| 7 | 1.3595 | **0.43582** | 0.43445 |
| 8 | 1.3561 | 0.43562 | 0.43318 |

- The best epoch moved from 5 to 7 (selected checkpoint = epoch 7). The curve climbs more slowly
  and is still flat to rising at epoch 8, where the parent fell. That fits the regulariser removing
  the late-epoch overfit.
- The peak value is about the same as the parent's: 0.43582 vs 0.43575, +0.00007. Internal val does
  not show a level gain, only a shift in the shape of the curve. The search score is the judge.
- Training loss is higher at every epoch (1.356 vs 1.330 at epoch 8), as expected with dropout
  active in training.

## Runtime
- Training: 414 s fit (about 47.8 s/epoch) vs the parent's 415 s, so +0%. The functional weight
  substitution keeps the full-sequence cuDNN speed, well inside the +30% kill limit.
- Inference: self-check (infer image, search seq 0, determinism) gave 31.2 us/row, deterministic,
  no errors, 107 MB peak RSS. That is under the ~49 us/row local budget (L-14). The artifact is
  0.95 MB (model.onnx) and has the same graph as the parent.

## Notes
- Only one arm was run (p = 0.25, locked 0.1), as the brief asked. The idea card also lists p = 0.1.
- Because the curve is still flat or rising at epoch 8, a longer schedule or a 6-epoch anneal (L-13)
  might interact differently with this regulariser. That is untested.
