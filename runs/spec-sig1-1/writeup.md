# spec-sig1-1: sig-1, discrete lattice head with metric-optimal decoding

Parent: baseline-gru-v2-s2 (git 7dfb353). Operator: mutation. Arm: tuned_specialist. Seed 2. Commit 68bbf3f.

## What changed
The trunk, optimiser, schedule, epochs (8), batch size, val split and seed are the parent's. Only the head, the loss and the decoding are new.
- New model `src/models/gru_lattice.py` (registry name `gru_lattice`, config `"loss": "lattice_ce"`). It uses the same 2x128 GRU trunk on raw features with full-sequence BPTT, and one `Linear(128, 4 + 2*4*33)` head:
  - 4 unit-group logits, giving P(g | x_<=t).
  - For each target (t0, t1) and group g, a categorical over k in [-K_g, K_g], padded to 33 classes. The padding is masked with a constant -1e4.
- Labels come from train labels only, and are computed on the fly per batch on the GPU. The sequence's unit is the u in (0.12543, 0.24133, 0.46854, 0.65687) that minimises the mean |t/u - round(t/u)| over nonzero targets. Then k = clip(round(t/u_g), -K_g, K_g).
- Loss: plain cross-entropy on required rows (step >= 99), with no |y| weighting. Loss = CE(group) + CE(k0 | true g) + CE(k1 | true g). Only the true group's k-head gets k-gradient. This is the exact factorisation of the CE on the joint (g, k).
- Decoding happens inside `forward()`, so it is part of the exported ONNX graph:
  f_j = sum_g P(g) sum_k p_j(k|g) |y_c| y_c / max(sum_g P(g) sum_k p_j(k|g) |y_c|, 1e-6), with y_c = clip(u_g k, -2, 2).
  `model.decode_mode = "ep"` gives E_P[y_c] instead. It is used only for the ablation.
- `src/train.py`: the loss dispatches to `model.loss` for `lattice_ce`, and the CE parts are logged. `src/main.py`: there is a label-unit audit in `probe`, an internal-val E_P monitor after fit, and `preds/search_ep.npy`.

### Choices and deviations
- **I used per-target categorical heads over k, not the joint (s, delta) lattice.** The metric decode needs only the per-target marginals p_j(k|g), so the joint adds nothing at decode time. The joint would need (2K+1)^2 cells per group: 1089 + 361 + 121 + 81 = 1652 logits, against 148 here. That is about 13x the head matmul (roughly the same MACs as the whole GRU), which would push the 1-thread ONNX cost toward the 60 us/row limit. It would also take about 11x the logit memory in full-sequence training. The joint's s/delta parity structure can only reach the marginals through the shared hidden state, and the shared trunk already provides that.
- **The clip bounds are K_g = ceil(2/u_g) = 16/9/5/4, not 16/8/4/3.** Merging classes beyond the bound is exact only if u_g*K_g >= 2. That holds for 0.12543*16 = 2.007 but fails for the brief's 8/4/3: 0.24133*8 = 1.93, 0.46854*4 = 1.87 and 0.65687*3 = 1.97. With K = 9/5/4 the top class decodes exactly to clip(u k) = 2, which keeps the brief's own exactness rationale. The cost is 6 extra classes per target.

## Probe results
- Label-unit audit over all 9537 train sequences (`probe` stage):
  - Group counts: 1191 (0.12543), 1156 (0.24133), 3088 (0.46854) and 4102 (0.65687).
  - The worst best-fit residual is 3.8e-4. The smallest runner-up residual is 0.060, so every sequence's unit is unambiguous.
  - Share of label values beyond K_g, merged into the top class: 4.6% / 3.3% / 1.6% / 0.8%.
- Mini end-to-end run (256 seqs, 1 epoch, `runs/spec-sig1-1/probe/`): fit, predict, export and the infer-image self-check all ran. The ONNX row-by-row output matched the batched GPU output to a max abs diff of 1.3e-6.

## Training curves (internal val: 256 fold-0 train seqs, same as the parent)
| epoch | loss | ce_g | ce_k0 | ce_k1 | val WP (f*) |
|---|---|---|---|---|---|
| 1 | 4.231 | 0.331 | 1.950 | 1.950 | 0.2806 |
| 2 | 3.470 | 0.0218 | 1.723 | 1.725 | 0.3558 |
| 3 | 3.382 | 0.0084 | 1.686 | 1.688 | 0.3885 |
| 4 | 3.333 | 0.0054 | 1.664 | 1.664 | 0.4029 |
| 5 | 3.293 | 0.0022 | 1.646 | 1.645 | 0.4088 |
| 6 | 3.282 | 0.0016 | 1.641 | 1.640 | 0.4120 |
| 7 | 3.282 | 0.0012 | 1.640 | 1.640 | 0.4135 |
| 8 | 3.277 | 0.0012 | 1.639 | 1.638 | 0.4137 |

- The best epoch is 8, and the curve is still rising slightly at the end.
- Same weights decoded with E_P[y_c]: internal val WP 0.3931. The f* decode is clearly better than E_P on internal val.
- For reference, the parent's internal val on the same 256 seqs was 0.3714, 0.3943, ..., 0.4062 at epoch 8. The lattice model starts slower (epochs 1-3) and overtakes it from epoch 5.
- These are internal train-split monitors only, not scores. Search and vault scoring is left to the orchestrator.
- The group head converges fast: ce_g is 0.001 per row by the end, so P(g) is essentially one-hot after the warm-up.

## Ablation output
`preds/search_ep.npy` has the same shape and dtype and comes from the same weights, decoded with E_P[y_c]. Score it separately to split the decoding gain from the head gain. It correlates 0.82 with the f* preds on search (t0).

## Runtime
- Training: fit 499 s (first epoch about 96 s including memmap warm-up, then about 55 s/epoch against the parent's 46 s). Predicting search, search_ep and vault takes about 25 s.
- Inference self-check (infer image, search seq 0, 1 thread): **43.9 us/row**, deterministic, no errors, peak RSS 102 MB. That is about +11 us over the parent's 32.5. The head is now 268 outputs instead of 2, followed by two softmaxes and the decode reductions.
- model.onnx is 0.91 MB.
- Parity, ONNX row-by-row against the batched fp32 GPU preds on search seq 0: max abs diff 1.2e-5.

## Surprises and notes
- The f* predictions are strongly negative on average (search mean -0.61/-0.63, std 0.35/0.41). This is expected: E_Q weights by |y| and the targets are mostly negative-cost. Pearson is affine-invariant, but the clipping at +/-2 in the metric is not. Predictions stay well inside [-2, 2], so this should not matter.
- The joint (k0, k1) parity structure is not modelled explicitly. If this node survives, one cheap follow-up is a joint head for the two large-unit groups only (81 + 121 cells), where s = -1/-2 dominates.
