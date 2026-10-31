# ts-e1-1: BatchEnsemble K=4 on the batch axis of the stock GRU (idea e-1)

Parent: cons-level-1 (gru_innov 2x128, wmse + level loss lambda 0.5, 6 epochs OneCycle, seed 2). Worktree base
ae2e444, commit 8f5ebf0. Arm: tuned_specialist. Operator: mutation. GPU 1.

## What changed and why
- New model `src/models/gru_innov_be.py` (`"model": "gru_innov_be"`, `be_k` 4, `be_init` "sign", `be_init_sd` 0.5,
  `be_loss` "member", `be_chunk` 2 by default). The parent's causal front-end ([x | e | bits], 227 wide, AR(1)
  constants fitted on train only, as in the parent) feeds K=4 members. The members share every GRU weight and
  differ only through fast weights that fit around a stock GRU node:
  - layer 1: per-member input scale `s_in[k]` (227), plus a per-member gate bias. The bias comes from K one-hot
    columns appended to the layer-1 input (layer-1 input is 227+4 wide);
  - between the layers: per-member scale `s_hid[k]` (128);
  - per-member heads Linear(128 -> 2). The prediction is the mean of the 4 heads.
  - Init: `s_in` and `s_hid` are 1 +- 0.5 with random signs (BatchEnsemble-style random-sign init around 1).
    Heads use the nn.Linear default init, drawn independently per member. One-hot columns use the GRU default
    init. Everything is trainable.
  - The paper's output-side scale inside the cell is not possible with a stock GRU node, as the idea says.
- Training (`src/train.py`): each minibatch is tiled along the batch axis (member-major) and stays in cuDNN.
  **Loss: the parent's loss (wmse + 0.5 level term) on each member's output, averaged over members (standard
  BatchEnsemble).** I did not need loss on the averaged output: at epoch 1 the members were already diverse
  and close to each other in quality (see the table). Memory: all 4 members at batch 32 (cuDNN batch 128,
  T = 20000) OOM on the 40 GB A100. So the 4 members run as 2 groups of 2 (cuDNN batch 64), each with its own
  backward, and the gradients accumulate. The summed frac-weighted group losses equal the all-member loss
  exactly (unit-tested), so this is the same objective and gradient, not an approximation.
  `src/main.py` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, because a 13.7 GB cuDNN backward
  workspace failed on fragmentation. GPU inference uses 16 sequences per call (cuDNN batch 64)
  (`predict_batch_size`). At 64 x 4 cuDNN asked for 43 GB in fp32 eval. None of this changes the parent's
  numerics.
- Seed, lr, OneCycle, grad clip, batch 32 sequences, 6 epochs and the best-val-epoch rule are unchanged.
  The best epoch was 6, the final annealed checkpoint (L-13/L-17).
- Export: `StepWrapper.write_onnx` builds the graph directly from the torch weights, with no torch.onnx trace.
  `src/export.py` calls `write_onnx` when it is present. Graph: `features [1,4,232]` -> GRU(batch 4) -> Mul `s_hid`
  [1,4,128] -> GRU(batch 4) -> Reshape [1,512] -> Gemm (stacked heads / K, mean bias) -> prediction [1,2].
  That is 5 nodes. The event-bit columns use the parent's fast-path cell layout (4 cells, the gap cell has zero
  weight), then come the 4 one-hot columns. model.onnx is 959,248 bytes (parent 947,906).
  The input constants (`s1` [4,228], `be_k`) are in input_constants.json.
- `src/solution_innov_be.py` (= submission/solution.py) uses the parent's fast front-end unchanged: ping-pong
  feature vectors and IOBinding with ping-pong hidden states. It then does one broadcast `np.multiply(f, s1, out=buf[0,:,:228])`
  into a single preallocated [1,4,232] input buffer, whose one-hot tail is constant. All state resets on a new seq_ix.
- `tests/test_gru_innov_be.py` passes. It checks that the forward pass equals the mean of the members, that the
  members differ, that chunked equals full, and that tiled/grouped member loss equals the mean of per-member
  losses. It also runs the exported submission row by row against torch over 2 sequences with a reset:
  max diff 2.2e-7.

## Probe
- `probe` stage (64 seqs, 1 epoch): first OOM at the 4x tiled batch (see above), then OK after the member
  grouping and allocator fix. Epoch 1 of the full run served as the starvation/diversity gate: K-avg 0.41044
  vs the parent 0.41005, members 0.4013 to 0.4085, pairwise rms 0.121. The members were neither starved nor
  identical, so the run continued.
- My first full launch died at the end of epoch 1 in internal-val prediction (cuDNN fp32 eval at batch 256
  wanted 43 GB). I fixed it with `predict_batch_size` and relaunched from scratch. The run reported below is
  the relaunched one.

## Training curve (internal val, 256 fold-0 train seqs, fp32 predict; parent = cons-level-1, same seed)
| epoch | loss (mean over members) | s/epoch | K-avg val_wp | parent val_wp | member 0 | member 1 | member 2 | member 3 | pairwise rms mean (min) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.1867 | 138 | 0.41044 | 0.41005 | 0.40701 | 0.40641 | 0.40852 | 0.40133 | 0.1207 (0.1124) |
| 2 | 2.0522 | 138 | 0.42505 | 0.42516 | 0.42232 | 0.42136 | 0.42177 | 0.42228 | 0.1127 (0.1070) |
| 3 | 2.0253 | 137 | 0.43206 | 0.43194 | 0.42843 | 0.42886 | 0.43055 | 0.42903 | 0.1048 (0.1017) |
| 4 | 2.0080 | 138 | 0.43598 | 0.43584 | 0.43303 | 0.43285 | 0.43318 | 0.43338 | 0.1075 (0.1049) |
| 5 | 1.9897 | 137 | 0.43800 | 0.43773 | 0.43501 | 0.43511 | 0.43544 | 0.43453 | 0.1102 (0.1072) |
| 6 | 1.9847 | 138 | 0.43859 | 0.43810 | 0.43559 | 0.43564 | 0.43573 | 0.43531 | 0.1115 (0.1086) |

Epoch 6 pairwise rms matrix (rows >= 99, both targets): 0-1 0.1086, 0-2 0.1113, 0-3 0.1111, 1-2 0.1113,
1-3 0.1128, 2-3 0.1141. Member rms to the K-mean: 0.067 to 0.070.

Against the brief's kill criteria (the orchestrator decides):
- Diversity: pairwise rms 0.111 (min 0.109) is well above the 0.05 kill line. It is about 0.79 of the
  independent-seed spread (0.141).
- K-avg vs the parent at epoch 6: 0.43859 vs 0.43810 (+0.0005), above the parent. No warning, but the margin
  is small and within internal-val noise.
- Members: each is 0.0024 to 0.0028 below the parent at epoch 6, a much smaller gap than MIMO e-2 (-0.009 to
  -0.010). Averaging adds +0.0030 over the mean member (0.43557). So the shared-weight members are slightly
  weaker than a solo core, and the ensemble gain only just overtakes that loss on internal val. Internal val is
  noisy and is not the selection criterion (L-15). The orchestrator's search score decides.

## Runtime
- Training: fit 905 s (about 138 s/epoch, 2.9x the parent's 48 s/epoch, because 4 members run as 2 sequential
  cuDNN groups). Diagnostics add a few seconds per epoch. Predicting search and vault took 22 s.
- Parity: row-by-row ONNX (infer image, run_solution on search rows 0 and 1) against batched GPU preds/search.npy
  gives max abs diff 1.07e-5 and mean 8.5e-7 (tolerance 2e-3).
- Inference timing, same harness, interleaved A/B in one process pinned to one CPU (infer image,
  `runs/ts-e1-1/timing/ab.py`, search row 0, 10k rows x 6 reps): parent cons-level-1 submission 65.3 us/row,
  ts-e1-1 96.8 us/row, **ratio 1.483** (per-rep 1.481 to 1.487). Before training, a random-weight export of the
  same graph gave 1.497. This is below the 1.6x kill line. The node was heavily loaded (load average about 17
  on 8 cores, a Xeon 6248R), so the absolute us/row here are not valid; only the ratio matters. Applied to the
  parent's scorer-measured 30.7 us/row, the ratio projects to about 45.5 us/row, under the ~49 us/row budget
  but with little headroom.
- Selfcheck (`logs/selfcheck.json`, run_solution, search rows 0 and 1, determinism on): deterministic, no
  errors, peak RSS 128 MB, 104.5 us/row unpinned on the loaded node. Under the same load the parent measured
  75.0 in the same harness (`timing/parent_a.json`). The brief's "> 60 us/row" rule cannot be applied to
  absolute numbers on this node at this load.
- Artifact: model.onnx 0.96 MB + input_constants.json 25 KB + solution.py.

## Surprises / notes
- Memory, not compute, was the training obstacle. Full-sequence (20k-step) BPTT at a 4x tiled batch does not fit
  in 40 GB. Grouping members with gradient accumulation solves it exactly, at the cost of 2.9x the parent's
  epoch time.
- Diversity barely changes over training (0.12 -> 0.105 -> 0.11). The random-sign fast weights keep the members
  apart at the end of the anneal, unlike EMA/SWA (L-16).
- The tiny val gain (+0.0005) relative to the member/ensemble decomposition (-0.0025 member, +0.0030 ensemble)
  suggests shared weights cost most of what the 4 members recover. Search decides.
- Files: ckpt/model.pt, train_meta.json (per-epoch history includes val_wp_members, pair_rms,
  member_rms_to_mean), timing/ (ab.py, parity.py, export_random.py, parent_a.json, rand_a.json).
