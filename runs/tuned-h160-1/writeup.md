# tuned-h160-1: gru_innov 2x160 (capacity-h160)

Parent: cons-ep6-1 (gru_innov 2x128, wmse, seed 2, 6 epochs). Arm: tuned_specialist. Operator: mutation.

## What changed and why
- The only change is in the config: `"hidden": 160` (was 128). Everything else is the same as cons-ep6-1: layers 2,
  seed 2, epochs 6, wmse, lr 1e-3, batch 32, val_seqs 256, grad_clip 1.0, warmup_frac 0.05.
- Code is exp/speed-1 (acdd9be). It has the same gru_innov model as the parent's 6a73f0a, plus the fast export path
  (lean ONNX core, src/solution_innov_fast.py). That path doesn't depend on hidden size, so no code edits were needed. The worktree commit
  e35228c is empty and only marks the run.
- Motivation: the fast path freed runtime, and a 3-seed ensemble gains +0.0036 on search. That suggests
  variance or capacity limits. Per the speed menu, 160 is the largest size clearly under the budget.

## Probe
- 64 seqs, 1 epoch: ran without errors in 19 s (val_wp 0.069 on 32 seqs, which is meaningless at this scale).

## Training curve (internal val, 256 train-split seqs, |y|-weighted Pearson)
| epoch | loss | val_wp (H160) | val_wp (parent H128) |
|---|---|---|---|
| 1 | 1.4927 | 0.40706 | 0.40683 |
| 2 | 1.3950 | 0.42437 | 0.42341 |
| 3 | 1.3759 | 0.43079 | 0.42951 |
| 4 | 1.3618 | 0.43492 | 0.43439 |
| 5 | 1.3462 | 0.43568 | 0.43543 |
| 6 | 1.3397 | 0.43606 | 0.43598 |

- best_epoch = 6. The curve doesn't peak clearly before epoch 6: it is still rising slightly, though
  flattening (+0.0004 from epoch 5 to 6). This matches L-9 and L-13.
- Train loss ends lower than the parent's (1.3397 vs 1.3460), but internal val is nearly the same at every epoch
  (+0.0001 at epoch 6, within noise). The extra capacity is going into fitting the training data, not into
  val. The internal-val signal therefore doesn't support the +0.003 hypothesis; the search score decides.

## Runtime
- Training: fit_s 1323 s (about 195-238 s/epoch, against about 48 s/epoch for the parent). Part of this is
  probably GPU sharing or contention on GPU 1, and part may be the slower H160 kernel path. Not
  investigated.
- Batched GPU prediction: search 7 s, vault 11 s.
- Inference self-check (infer image, search split, 1 seq): 41.2 us/row (with --determinism; deterministic = true),
  and 40.5 us/row on a second run. No errors; peak RSS about 110 MB. The local 41 us/row is under both the 45 us/row kill threshold and
  the ~49 us/row local budget (projected platform about 1.4 x 41 = 58 us/row, against the 68 us/row limit), with about 15% margin.
- Artifact: model.onnx 1.37 MB (just above the ~1.3 MB cache cliff noted in L-14), total about 1.38 MB.

## Surprises
- Training ran about 4x slower per epoch than the parent. This was most likely GPU 1 contention, but it is worth checking before
  scheduling more H160 runs.
- Internal val is nearly identical to H128, which is weak evidence that width isn't the bottleneck.
