# cons-e2-1: MIMO superposed members (idea e-2, also c-8)

Parent: cons-level-1 (gru_innov 2x128, wmse + level loss lambda 0.5, 6 epochs OneCycle, seed 2). Worktree base
ae2e444, commit c33b754. Arm: conservative. Operator: mutation.

## What changed and why
- New model `src/models/gru_innov_mimo.py` (`"model": "gru_innov_mimo"`, `mimo_k` 3, `mimo_rho` 0.4).
  Each of K=3 slots runs the parent's causal front-end ([x | e | bits], 227 wide, one shared set of AR(1)
  constants fitted on train exactly as in the parent). The K vectors are concatenated slot-major into layer 1
  (nn.GRU 681 -> 128), then layer 2 is 128 -> 128, and the head is Linear(128 -> 2K). Head k gives the
  predictions for slot k.
- `src/data.py: MimoBatchLoader`. Each slot walks its own independent permutation of the train indices. With
  probability rho = 0.4 an example repeats slot 0's sequence in all slots (observed fraction about 0.4).
  Each distinct sequence in a batch is read once and gathered into the slots. Batch size is 32 examples
  (each of K sequences) and there are 290 steps per epoch, as in the parent.
- `src/train.py: fit`. The loss is the mean over heads of the parent's loss (wmse + 0.5 level term) on each
  slot's labels. Internal val per epoch is computed with the mean head (repeated input) as before. Each head
  alone is also logged (`val_wp_heads`). Seed, lr, OneCycle, grad clip, epochs and the best-val-epoch rule
  are unchanged.
- `src/main.py`. After fit the K-slot net is saved to `ckpt/mimo.pt`, and `post_fit` writes the diagnostics
  and collapses it. Collapsing sums the layer-1 `weight_ih` over the 3 slot blocks (the bias is unchanged)
  and averages the 3 head weights and biases. The result is a plain `InnovGRU`, saved as `ckpt/model.pt`.
  `load_model` uses `build_deploy`, so preds/ and the export both come from the collapsed model.
  The export is the parent's fast path, unchanged. `model.onnx` is 947,906 bytes, identical in size to
  cons-level-1's, and `solution.py` is byte-identical.
- `tests/test_mimo.py` passes. In float64 the collapsed model equals the K-slot net with repeated input
  (atol 1e-10). The mean head equals the mean of the per-head outputs, and the 4-d path with equal slots
  equals the repeated path. It also checks loader shapes, slot-0 permutation coverage and the repetition
  fraction.

## Probe
- `probe` stage (64 seqs, 1 epoch): ran without errors.
- End-to-end probe in runs/cons-e2-1/probe/ (128 seqs, 1 epoch, fit + predict + export): collapse parity
  max abs diff 5.4e-7, and the exported graph has the parent's size. These are throwaway artifacts
  (about 450 MB of probe preds/ckpt). A hook blocked me from deleting them, so the orchestrator can remove
  runs/cons-e2-1/probe/.

## Training curve (internal val, 256 fold-0 train seqs, fp32 predict)
| epoch | loss (mean over heads) | val_wp collapsed/mean head | head 0 | head 1 | head 2 | parent val_wp |
|---|---|---|---|---|---|---|
| 1 | 2.2259 | 0.40783 | 0.40306 | 0.40180 | 0.40360 | 0.41005 |
| 2 | 2.1099 | 0.41640 | 0.41288 | 0.41259 | 0.41278 | 0.42516 |
| 3 | 2.0736 | 0.42284 | 0.42021 | 0.41940 | 0.41947 | 0.43194 |
| 4 | 2.0566 | 0.42925 | 0.42770 | 0.42574 | 0.42614 | 0.43584 |
| 5 | 2.0489 | 0.42990 | 0.42811 | 0.42730 | 0.42718 | 0.43773 |
| 6 | 2.0374 | 0.43074 | 0.42914 | 0.42800 | 0.42811 | 0.43810 |

Best epoch is 6, the final 6-epoch checkpoint (L-17). At epoch 6 on internal val:
- The collapsed model scores 0.43074, the same as the uncollapsed mean head (0.43074). Collapse parity on 32
  val seqs is 1.4e-6 max abs diff.
- The collapsed model is 0.0074 below the parent.
- Each head alone is 0.0090 to 0.0101 below the parent. That is past the brief's 0.006 starvation threshold
  at every epoch from 2 on.
- Averaging the heads adds about +0.0022 over the mean single head (0.43074 vs about 0.42842). The members
  differ, but the ensemble gain does not cover the per-member loss.
- So the subnetworks look starved at H 128 on internal val. Per the brief, one retry at H 160 is allowed.
  I did not run it. Internal val is not the selection criterion; the orchestrator's search and masked
  scores decide.

## Runtime
- Training: fit 1662 s (236-279 s/epoch, against the parent's 48 s/epoch; 3 extra val passes per epoch are
  included). The slowdown is mostly the host loader, which reads about 2.2x as many sequences per batch and
  makes two extra gather/transpose copies in a single thread. GPU compute is also about 3x for the
  front-end. Predicting search and vault took 21 s.
- Inference self-check (infer image, search, 1 seq, determinism on): 81.4 us/row, deterministic, no errors,
  peak RSS 109 MB. The node is shared (load average about 19, Xeon 6248R). Run right afterwards under the same
  conditions, the parent's submission measured 77.4 us/row (logs/selfcheck_parent_ref.json); cons-level-1
  measured 31.6 when it was trained. The exported graph has exactly the parent's shape and size, so the
  number reflects node load, not the model. Per the brief I did not optimise inference.
- Artifact: model.onnx 0.95 MB + input_constants.json + solution.py (same as parent).

## Surprises / notes
- The heads' internal val is very close to each other (spread 0.001), so the members are about equally
  strong but each is clearly weaker than the single-task parent. That matches the idea's stated risk:
  the 128-unit state has to carry 3 superposed 20k-step streams.
- Files: ckpt/mimo.pt (K-slot net), ckpt/model.pt (collapsed, deployed), train_meta.json (adds
  val_wp_heads per epoch, val_wp_heads_final, val_wp_collapsed_final, collapse_parity_max_abs).
