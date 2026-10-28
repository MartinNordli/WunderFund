# cons-ema-1: EMA of the weights on cons-ep6-1

Arm: conservative. Operator: mutation. Parent: cons-ep6-1 (gru_innov 2x128, wmse, seed 2, 6 epochs, OneCycle).
idea_id: ema-weights (notes/retrieval/2026-10-28-brief.md, A1). Code: wt/cons-ema-1 @ ada6fc4, based on acdd9be (speed-1: same training code as the parent's 6a73f0a, plus the fast inference export path).

## What changed
- `src/train.py`: a new `EMA` class. A deep copy of the model is made after `fit_constants`, so the phi/c/inv_sigma buffers are copied once and stay constant. After every `opt.step(); sched.step()` it applies `ema = d_t*ema + (1-d_t)*w` to all parameters, with `d_t = min(0.998, (1+t)/(10+t))`. That is 291 steps/epoch and 1746 steps in total. The deep copy un-flattens the cuDNN GRU weights, so `flatten_parameters()` is called once after the copy. The EMA uses no RNG and does not touch the raw model, optimizer or loader, so the raw trajectory is the parent's.
- Each epoch logs internal val (256 train seqs, true labels) for the raw weights (`val_wp`) and the EMA weights (`val_wp_ema`).
- With `cfg["ema"]`, `fit` returns the EMA model at the end of the last epoch, with no best-epoch pick. ckpt/model.pt, preds/ and submission/ therefore all use the EMA weights. The raw final weights are saved to ckpt/model_raw.pt (`src/main.py`).
- Config: the parent's config plus `"ema": 0.998`. Inference graph and solution.py are unchanged (L-8): EMA only changes the weight values.

## Probe
The probe stage (64 seqs, 1 epoch) ran OK. The first attempt raised the cuDNN "weights not contiguous" warning for the EMA copy, and the flatten fix removed it.

## Determinism sanity check (raw weights vs cons-ep6-1)
The raw trajectory is bit-identical to the parent. Per-epoch train loss and val_wp match cons-ep6-1's train_meta.json to every printed digit. The epoch-6 raw val is 0.43598223455812446 in both runs. So any search difference against cons-ep6-1 comes from EMA alone.

## Training curve (internal val, 256 train seqs)
| epoch | loss | val raw | val EMA | EMA - raw |
|---|---|---|---|---|
| 1 | 1.49834 | 0.40683 | 0.40954 | +0.00271 |
| 2 | 1.39635 | 0.42341 | 0.42709 | +0.00367 |
| 3 | 1.37735 | 0.42951 | 0.43249 | +0.00298 |
| 4 | 1.36464 | 0.43439 | 0.43477 | +0.00039 |
| 5 | 1.35045 | 0.43543 | 0.43597 | +0.00054 |
| 6 | 1.34599 | 0.43598 | 0.43603 | +0.00005 |

How to read this:
- While the LR is high (epochs 1-3), EMA gives a clear gain of +0.003 to +0.004. That is the expected noise-averaging effect.
- Once OneCycle anneals the LR toward 0 (epochs 4-6), the raw weights stop moving much and EMA (half-life ~350 steps, about 1.2 epochs) adds almost nothing. The gain at the deployed epoch-6 checkpoint is +0.00005 on internal val.
- That is far below the +0.0015 kill threshold. L-15 (from cons-distill-1) warns that internal val is a weak proxy: a +0.0017 internal gain there came out at 0.0000 on search. Even so, I do not expect a search gain at the deployed checkpoint. The EMA's main value would be with a non-annealed schedule (constant or high LR at the end) or for mid-schedule snapshots.

## Runtime
- Training: fit_s 355 s. The parent took 320 s. The extra time is the second val pass per epoch (~5 s/epoch), and these epochs also ran ~3-5 s slower than the parent's.
- Prediction: search 6 s, vault 15 s.
- Inference: self-check in the infer image on 1 search seq gave 33.0 us/row, deterministic=true, peak RSS 110 MB. solution.py and the graph are the same as speed-1's fast path. Artifact: ~0.95 MB ONNX plus constants.

## Surprises
The only surprise is how completely the annealed OneCycle tail already does the EMA's job. Nothing else was unexpected.
