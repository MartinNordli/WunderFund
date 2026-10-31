# pp-e5-1: e-5 test-time block-mask ensemble of cons-speckle-1 (no training). STATUS: FAILED at stage 0

Parent: cons-speckle-1 (gru_innov 2x128, speckle 0.15 + column dropout 0.05 + i1-vol block dropout 0.1, epoch-7
checkpoint). Mutation, ensemble arm. CPU only (gpu none, 4 torch threads). Commit 06111bf.

## What was built
- `src/tta_mask.py`: member keep-masks over the 224 x|e columns. Event bits are never masked, and there is no
  rescaling, the same as in training. The masks are applied after the innovations are computed from the clean x.
  The file also has a CPU batched multi-member predict (one front-end pass per chunk, then each member runs with
  its own GRU state) and the `stage0` / `predict` / `export` stages.
- `src/fast_innov.build_graph(..., batch=K)`: the GRU core runs at batch K on [1, K, n_in] features and
  [1, K, 128] states. A ReduceMean over the batch axis comes before the linear head, which is exactly the mean of
  the K heads. batch=1 gives the unchanged graph.
- `src/solution_innov_fast_k.py`: the fast solution plus one `np.multiply(row, masks[1,K,n_in], out=feat)` per
  row. The masks are constants in input_constants.json, so the output is deterministic.
- `tests/test_tta_mask.py`: on 2 search seqs x 600 rows, the ONNX batch-4 row-by-row output matches the torch mean
  of the 4 masked passes to 1.0e-6 max abs. The part-chunks are disjoint.

## Stage 0 (256 internal-val train seqs = the fold-0 val of the parent; all rows >= 99; eval/metric.global_wp)
The unmasked CPU prediction reproduces the parent's epoch-7 val_wp exactly: 0.43648. Half A is seqs 0-127
(0.42920) and half B is seqs 128-255 (0.44413), as contiguous halves because of chain autocorrelation.
There are 28 member masks. Each member alone loses to the unmasked view:
- 5% random columns (the training col_drop distribution): -0.0006 to -0.0045 (rms vs unmasked 0.05-0.09)
- i1vol block: -0.0033 (rms 0.085)
- 5% disjoint chunks (part20): -0.0011 to -0.0022 (rms 0.056-0.070)
- 10% / 20% chunks: -0.003 to -0.016 / -0.008 to -0.024
- 15% random columns: -0.008 / -0.012
- feature-paired 5% (x and e together): -0.0016 to -0.0147
- Untrained blocks: i0 volumes -0.077, a-features -0.015, i1 trades -0.012, i0 trades -0.011

K=4 sets, gain vs unmasked (all / A / B), mean pairwise member rms:

| set | all | A | B | pair rms |
|---|---|---|---|---|
| none + i1vol + col5 x2 | -0.00026 | -0.00060 | +0.00009 | 0.086 |
| col5 x4 (training distribution) | -0.00064 | -0.00056 | -0.00071 | 0.104 |
| none + col5 x3 | -0.00005 | -0.00025 | +0.00016 | 0.091 |
| none + i1vol + col15 x2 | -0.00140 | -0.00108 | -0.00173 | 0.132 |
| part20 x4 (disjoint 5%) | +0.00019 | +0.00019 | +0.00020 | 0.088 |
| none + part20 x3 | +0.00015 | +0.00032 | -0.00004 | 0.076 |
| none + i1vol + part20 x2 | +0.00016 | -0.00002 | +0.00034 | 0.085 |
| part10 x4 | -0.00106 | -0.00019 | -0.00196 | 0.166 |
| none + part10 x3 | +0.00020 | +0.00020 | +0.00018 | 0.130 |
| part5 x4 | -0.00222 | +0.00028 | -0.00483 | 0.225 |
| none + part5 x3 | -0.00168 | +0.00035 | -0.00379 | 0.202 |
| fpart20 x4 | -0.00067 | -0.00114 | -0.00017 | 0.135 |
| none + fpart20 x3 | -0.00080 | -0.00139 | -0.00018 | 0.120 |
| none + i1vol + i0vol + afeat | -0.00635 | -0.00576 | -0.00693 | 0.229 |
| none + i1vol + i1trade + i0trade | -0.00042 | -0.00028 | -0.00059 | 0.154 |

Cross-fitted:
- Selecting on A picks none + part5 x3 (+0.00035 on A), which gives **-0.00379 on B**.
- Selecting on B picks none + i1vol + part20 x2 (+0.00034 on B), which gives **-0.00002 on A**.
- The best in-sample gain on all 256 seqs is +0.0002 (none + part10 x3 / part20 x4). That is 10x below the gate
  and inside the internal-val noise (seq-bootstrap sd about 0.001).
- Gate (cross-fitted >= +0.002): **failed**. Stage 1 (search/vault preds, final submission) was not run, as the
  brief directs.

## Why it fails (interpretation)
- The members do differ: pairwise rms is 0.08-0.10 for the 5% masks, against 0.141 between independent seeds.
  But the diversity comes with a cost. Every masked member is individually 0.001-0.005 worse, and the differences
  come from removing information from one fixed function, not from independent fitting errors.
- Averaging recovers about the members' own loss (0 to +0.0002 net) and nothing more. Masks large enough to buy
  more diversity (10-20%) cost more than averaging returns.
- So the random-subspace effect on one weight set is roughly zero here. Seed ensembles diversify weights; this
  only diversifies inputs.
- Implication for the brief's follow-up: a block-dropout model on the cons-level-1 recipe trained "for K=4" is
  not supported by this evidence.

## Runtime
- Stage-0 CPU predict: 28 members x 256 seqs in 919 s (4 threads, shared node).
- Same-session self-check on search seqs 0-2 (infer image, determinism on; the node was heavily loaded, load
  average about 23):
  - parent cons-speckle-1 submission: 76.7 us/row
  - batch-4 masked submission (logs/test_export/submission, members none, i1vol, part20_0, part20_1): 106.5 us/row
  - The ratio is 1.39x, consistent with the batch-K premise of about 1.5x (probe-jax notes). Both are
    deterministic, with peak RSS about 134 MB.
- The absolute us/row is inflated by node load. The parent measured 30.6 us/row on 2026-10-28.

## Files
- runs/pp-e5-1/stage0/stage0.json: all numbers above.
- runs/pp-e5-1/stage0/member_val_preds.npy: (28, 256, 20000, 2) float32, 1.15 GB, member order in members.json.
  It can be reused for other test-time-view analyses on the parent, or deleted.
- runs/pp-e5-1/logs/test_export/submission: the parity-tested batch-4 submission. It is not a deliverable.
- runs/pp-e5-1/logs/tta.log, selfcheck_parent.json, selfcheck_k4.json, test_export/logs/test_tta_mask.json.
- No preds/ and no submission/: the gate failed before stage 1.

## Untested
- A mean-field input rescale (x/e times 0.8) to match the training-time zero fraction. It is a different idea,
  not e-5.
