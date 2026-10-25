# cons-gm1-1: gm-1 variant A, |clip y|-weighted MSE

Parent: baseline-gru-v2-s2 (2x128 GRU, raw features, full-sequence BPTT, 8 epochs, bs 32, seed 2).
Idea gm-1, operator mutation, arm conservative, split_v2.

## What changed and why
Only `"loss": "mse"` became `"loss": "wmse"` in config.json. No code changed: `loss_fn(kind="wmse")`
already existed in src/train.py. It weights the squared error on clip(y, -2, 2) by |clip y| over the
required rows (step >= 99). The minimiser of that loss is f* = E[|y| y | x] / E[|y| | x], the population
optimum of the |y|-weighted Pearson metric (I-1), rather than E[y | x]. Seed, data order, epochs,
schedule and architecture are identical to the parent, so the paired comparison isolates the loss.
Commit 5e0f98e on exp/cons-gm1-1 adds only runs/cons-gm1-1/config.json.

## Probe
None (config-only change, as the brief specifies).

## Training curve (internal val: the first 256 fold-0 train seqs, all required rows)
| epoch | parent val_wp | cons-gm1-1 val_wp | cons-gm1-1 train loss (wmse) |
|---|---|---|---|
| 1 | 0.3714 | 0.3831 | 1.5405 |
| 2 | 0.3943 | 0.4074 | 1.4211 |
| 3 | 0.3986 | 0.4116 | 1.3988 |
| 4 | 0.4024 | 0.4210 | 1.3874 |
| 5 | 0.4054 | 0.4248 | 1.3743 |
| 6 | 0.4053 | 0.4246 | 1.3684 |
| 7 | 0.4060 | 0.4260 | 1.3659 |
| 8 | 0.4062 | 0.4261 | 1.3628 |
The best epoch is 8, the same as the parent, so best-epoch selection on internal val has no effect.
These are internal monitoring numbers only: one seed, 256 sequences, no CI. They are not the scorer's
numbers. The val curve sits above the parent's at every epoch.

## Runtime
- Fit 666 s (epoch 1 took 324 s on a cold page cache; later epochs about 47 s each). Predicting
  search and vault took 15 s.
- Self-check (infer image, search seq 0, 1 worker): 32.7 us/row, deterministic, no errors, peak RSS 97 MB.
  The ONNX graph is unchanged (same architecture), so the artifact is about 0.68 MB.

## Surprises
None. The loss values are not comparable to the parent's MSE because of the |y| weighting.
