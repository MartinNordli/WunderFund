# rs-c5-1: sharpness-aware minimisation (SAM, rho 0.05) on cons-ep6-1

Arm: robust_simple. Operator: mutation. Parent: cons-ep6-1 (gru_innov 2x128, AR(1) innovations + event bits, wmse, seed 2, 6 epochs OneCycle).
idea_id: c-5 (notes/retrieval/2026-10-28-lens-c.jsonl). Code: wt/rs-c5-1 @ 5670ca5. It is based on 970f168 (exp/speed-1), which has the same training code as the parent's 6a73f0a plus the fast inference export.

## What changed
- `src/train.py`: two helpers, `sam_perturb` and `sam_restore`, plus a SAM branch in the training step that runs when `cfg["sam_rho"]` is set. Each batch does the following:
  1. Forward and backward at w.
  2. Compute the global L2 norm of the gradient and move every parameter by w += rho * g/||g||. A copy of w is saved first.
  3. zero_grad, then forward and backward on the same batch at the perturbed point.
  4. Copy w back exactly (no add/subtract round-off).
  5. clip_grad_norm_(1.0) on the second gradient, then the AdamW step and the OneCycle step.
  This is standard SAM (Foret et al. 2021), not ASAM. The perturbation uses the unclipped first gradient. A global clip would only rescale it, so the normalised direction is the same either way.
- The logged `loss` is still the loss at w. A new `loss_sam` logs the loss at the perturbed weights, so `loss_sam - loss` is a sharpness proxy.
- Config: the parent's config plus `"sam_rho": 0.05`. Seed, data order (the loader's own numpy RNG), batch size 32, lr 1e-3, OneCycle with 5% warm-up, 6 epochs and the 256-seq internal val are all unchanged. The model has no dropout, so the second forward pass uses no RNG. Inference graph and solution.py are unchanged; only the weight values differ.
- With `sam_rho` absent or 0 the code path is exactly the parent's.

## GPU note
The brief assigned GPU 1. On this node, GPU 1 fails CUDA context creation: "CUDA error: out of memory" at the first allocation, even for `torch.cuda.mem_get_info()`, while nvidia-smi showed 0 MiB used on both GPUs. GPU 0 worked, so every run here used GPU 0.

## Probe
- probe stage (64 seqs, 1 epoch): OK. SAM works with full-sequence BPTT and the cuDNN GRU, with no contiguity warnings, and fits in memory easily.
- Timing probe (1280 seqs = 40 steps, warm page cache, configs in probe_sam/ and probe_nosam/): 8.9 s without SAM, 14.4 s with SAM, so SAM costs about 1.6x per step. The first no-SAM attempt took 65 s because of a cold memmap.

## Training curve (internal val, 256 train seqs, true labels)
| epoch | loss (at w) | loss_sam (at w+eps) | val SAM | val parent | SAM - parent |
|---|---|---|---|---|---|
| 1 | 1.50764 | 1.55068 | 0.40190 | 0.40683 | -0.00493 |
| 2 | 1.40014 | 1.42150 | 0.42068 | 0.42341 | -0.00273 |
| 3 | 1.38137 | 1.39968 | 0.42634 | 0.42951 | -0.00317 |
| 4 | 1.37062 | 1.38825 | 0.43154 | 0.43439 | -0.00285 |
| 5 | 1.35955 | 1.37673 | 0.43271 | 0.43543 | -0.00272 |
| 6 | 1.35790 | 1.37485 | 0.43300 | 0.43598 | -0.00298 |

best_epoch = 6, so the deployed checkpoint is the final one, as in the parent.

How to read this:
- SAM is behind the parent on internal val at every epoch, by about 0.003 from epoch 2 on. The train loss at w is also higher (1.3579 vs 1.3460 at epoch 6). With a fixed 6-epoch budget, SAM underfits relative to the parent.
- The sharpness gap (loss_sam - loss) shrinks from 0.043 to 0.017 over training.
- Internal val is train-distribution data and a weak proxy for shifted rows (L-15). The hypothesis is about search_masked, which the scorer measures. Even so, a -0.003 internal deficit is a poor prior for a +0.002 masked gain.

## Runtime
- Training: fit_s 703 s, about 108 s/epoch with the first epoch at 123 s. The parent took 320 s (48 s/epoch) on the other node, so part of the 2.2x is the node.
- Prediction: search 13 s, vault 13 s.
- Inference: self-check in the infer image on 1 search seq gave 73.7 us/row, deterministic=true, peak RSS 110 MB, init 0.05 s. The figure is from the shared Xeon 6248R node, which is about 2.4x slower and noisy. Per the brief, the same graph measured about 73 us/row here vs 30.5 on the Xeon 8470. The graph and solution.py are identical to the parent's (fast gru_innov path), and the artifact is a 0.95 MB ONNX plus constants. I did not optimise inference, as the brief instructed.

## Surprises
- GPU 1 cannot be used on this node (see the GPU note).
- With rho 0.05, SAM slows convergence noticeably within the 6-epoch OneCycle budget. If the scorer shows masked robustness despite this, a smaller rho (0.01-0.02) or SAM only in the annealing phase would be the follow-ups. I did not run them here (one idea per run).
