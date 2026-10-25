# cons-gm1-2: gm-1 variant B, wmse + 0.1 * (1 - pooled batch weighted Pearson)

Parent: baseline-gru-v2-s2 (2x128 GRU, raw features, full-sequence BPTT, 8 epochs, bs 32, seed 2).
Idea gm-1, operator mutation, arm conservative, split_v2. Sibling: cons-gm1-1 (wmse only, same seed).

## What changed and why
- Config: `"loss": "wmse"`, `"pearson_lambda": 0.1`, `"pearson_min_seqs": 16`. Everything else equals
  the parent.
- Code (src/train.py, +25 lines, commit f7b3921 on exp/cons-gm1-2):
  - `pooled_wpearson(pred, y, mask)` is a differentiable |clip y|-weighted Pearson. It pools all masked
    required rows (step >= 99) of every sequence in the minibatch, as the scorer pools them. It is
    computed per target t0/t1 and averaged, with y and pred clipped to [-2, 2] like the scorer, in
    float64.
  - In fit(): loss = wmse + lambda * (1 - rho_w) when `pearson_lambda` > 0 and the batch has
    >= `pearson_min_seqs` sequences. Both keys default to off, so parent behaviour and configs are
    unchanged. The guard matters because 9281 train seqs / 32 leaves a final 1-sequence batch each
    epoch. On that batch, rho_w would be purely within-sequence, against the idea's ">= 16 sequences"
    requirement, so it gets only the wmse term (1 of 291 steps per epoch).
  - The epoch log adds `train_batch_rho` (the mean pooled rho over the training batches).
- tests/test_pooled_wpearson.py checks that `pooled_wpearson` matches the numpy metric monitor on
  pooled rows (abs diff < 1e-5), that its gradient is finite and that warm-up rows get zero gradient.
  It passes.

## Probe
Probe stage (64 seqs, 1 epoch): ran end to end in 11 s, loss 2.15, train_batch_rho -0.04, finite.

## Training curve (internal val: the first 256 fold-0 train seqs, all required rows)
| epoch | parent (mse) | cons-gm1-1 (wmse) | cons-gm1-2 val_wp | loss | train_batch_rho |
|---|---|---|---|---|---|
| 1 | 0.3714 | 0.3831 | 0.3834 | 1.6068 | 0.317 |
| 2 | 0.3943 | 0.4074 | 0.4079 | 1.4798 | 0.411 |
| 3 | 0.3986 | 0.4116 | 0.4130 | 1.4559 | 0.425 |
| 4 | 0.4024 | 0.4210 | 0.4215 | 1.4439 | 0.432 |
| 5 | 0.4054 | 0.4248 | 0.4254 | 1.4303 | 0.437 |
| 6 | 0.4053 | 0.4246 | 0.4252 | 1.4238 | 0.443 |
| 7 | 0.4060 | 0.4260 | 0.4265 | 1.4208 | 0.446 |
| 8 | 0.4062 | 0.4261 | 0.4265 | 1.4176 | 0.448 |
The best epoch is 8. These are internal monitoring numbers only (one seed, 256 seqs, no CI).

## Runtime
- Fit 397 s on a warm page cache (about 48 s/epoch versus 47 s for wmse alone, so the Pearson term
  costs about 2%). Predicting search and vault took 16 s.
- Self-check (infer image, search seq 0, 1 worker): 32.8 us/row, deterministic, no errors, peak RSS
  98 MB. model.onnx is 0.77 MB. The architecture is unchanged, so inference is unchanged.

## Surprises
- At lambda = 0.1 the run tracks cons-gm1-1 almost exactly (the val curves differ by <= 0.0015 at every
  epoch). The Pearson term is small next to wmse (about 1.4): 0.1 * (1 - 0.45) is about 0.055 of the
  loss, so its gradient share is modest. If the orchestrator wants this direction separated from
  wmse, the idea's lambda = 0.5 arm is the natural next step.
- train_batch_rho (in-sample, pooled over 32 seqs) ends at about 0.45, slightly above internal val, as
  expected from in-sample fitting.
