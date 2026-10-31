# dscale-half-1 / dscale-half-2: half-data scaling diagnostic (idea dscale)

Arm: diagnostic. Operator: mutation. Parent: cons-level-1 (ae2e444; gru_innov 2x128, wmse, level_lambda 0.5, seed 2,
6 epochs on 9281 train sequences). Code commit: 0ed55234 (branch exp/dscale-half-1). dscale-half-2 ran from a
detached worktree wt/dscale-half-2 at the same commit, because the launcher needs wt/<run_id> to exist. This file
covers both runs, and runs/dscale-half-2/writeup.md is a copy.

## What changed
- `src/main.py`: new config option `train_chain_half` (0 or 1, default absent, which gives the same behaviour as
  before) and a helper `chain_half_of(val)`. It splits the training sequences of `split_indices` (train minus the
  internal val) into two disjoint halves made of whole temporal chains:
  - Chains come from `data/splits/split_v2.json` `train_chain`. An assert checks that its `train_ids` match
    `data/dev/train_ids.npy`. I verified that `train_fold` equals `train_folds.npy`.
  - Strata are (fold, whether the chain contains an internal-val sequence). Within each stratum, chains are visited
    largest first, with ties broken by a fixed random permutation (rng 20261031). Each chain goes to the half that
    currently has fewer non-val sequences.
  - The internal val is unchanged: the same 256 sequences (the first 256 of fold 0) as the parent. They are removed
    from both halves.
- Verified split (logged in runs/dscale-half-1/logs/stdout.log):
  - Half 0 has 4641 sequences in 870 chains. Half 1 has 4640 sequences in 874 chains.
  - The halves share 0 sequences and 0 chains, their union is exactly the parent's 9281, and neither contains a
    val sequence.
  - Per-fold counts: half 0 [826, 954, 954, 953, 954], half 1 [826, 954, 953, 954, 953].
  - Non-val chain-mates of val sequences: 536 in each half. The parent has all 1072.
- Config: same as the parent, except `epochs` 12 (145 batches x 12 = 1740 optimizer steps, the same as the
  parent's 291 x 6 = 1746) and `train_chain_half` 0 (dscale-half-1) or 1 (dscale-half-2).
- Side effect, which is part of the treatment: the causal input constants (`fit_constants`) are fitted on 512
  sampled sequences of the half, not of the full train set.
- Export, ONNX graph and solution.py are the parent's fast path, unchanged. `submission/solution.py` is
  byte-identical to cons-level-1's.

## Probe
I ran no separate probe. The training path is unchanged. A launched check confirmed the split properties above
before the full runs.

## Internal-val curves (256 fold-0 seqs, val_wp)
The halves see half as many sequences per epoch, so half epoch 2k matches parent epoch k in optimizer steps.

| step-matched (parent ep) | parent cons-level-1 | half 0 (dscale-half-1) ep 2k-1 / 2k | half 1 (dscale-half-2) ep 2k-1 / 2k |
|---|---|---|---|
| 1 | 0.41005 | 0.38572 / 0.40875 | 0.38977 / 0.41480 |
| 2 | 0.42516 | 0.42040 / 0.42272 | 0.42022 / 0.42690 |
| 3 | 0.43194 | 0.42345 / **0.42541** | 0.43001 / **0.43064** |
| 4 | 0.43584 | 0.42115 / 0.42206 | 0.42974 / 0.42379 |
| 5 | 0.43773 | 0.42060 / 0.41485 | 0.42553 / 0.42326 |
| 6 | 0.43810 | 0.41374 / 0.41285 | 0.42139 / 0.42108 |

- Exported epoch: the best-val rule (unchanged) picked **epoch 6 of 12** for both halves. The parent exported its
  final epoch 6 of 6.
- Internal-val gap, parent best minus half best: 0.0127 (half 0) and 0.0075 (half 1), mean 0.0101. At the final
  checkpoint (L-17 view) the gap is 0.0253 and 0.0170.
- Training loss (wmse + 0.5 within) keeps falling to the end: 1.881 and 1.927 at epoch 12, against the parent's
  1.970 at epoch 6. Internal val peaks at epoch 6, so half-data runs overfit under this schedule. The parent never
  showed this on full data.

## Caveats for interpreting the search delta
1. Schedule confound. The halves' exported checkpoint is mid-OneCycle (epoch 6/12, LR still high, no anneal). The
   parent's checkpoint is fully annealed. Because the halves overfit, the step-matched 12-epoch schedule is not the
   best one for half data. A 6-epoch half run with the full anneal might do better, so the measured delta likely
   overstates the pure data effect somewhat. If the delta lands near a threshold, the cheap follow-up is the same
   halves with epochs 6.
2. Internal val is not clean. The parent trains on all 1072 non-val chain-mates of the val sequences and each half
   on 536, so the internal-val gap partly measures lost chain-mate leakage. Search is chain-disjoint from train
   (split_v2), so the search delta has no such issue.
3. Half-to-half spread on internal val is about 0.005, so the two runs should be averaged (delta = parent - mean
   of halves).

## Runtime
- Training: fit took 406 s (half 0) and 403 s (half 1), about 29.4 s/epoch. Predicting search and vault took
  about 18 s. The two runs ran at the same time on GPUs 0 and 1.
- Inference selfcheck (infer image, search split, 1 seq, determinism on): deterministic, no errors, peak RSS
  111 MB.
  - us_per_row: 76.2 (half 0) and 76.1 (half 1) when run concurrently, and 73.7 (half 0) when run alone.
  - The node is loaded now. The **parent's own submission**, timed in the same window, gives 74.8 us/row against
    31.6 when it was scored (logs/selfcheck_parent_ref.json). The graph and solution are identical to the parent's,
    so the real cost is unchanged (about 31 us/row).
  - These are diagnostic runs, not deployment candidates.
- Artifact: model.onnx 0.95 MB + input_constants.json + solution.py.

## Surprises
- Clear overfitting on half data under the 12-epoch schedule: internal val peaks at epoch 6, then falls by
  0.013 and 0.010 by epoch 12 while the training loss keeps dropping. With the full data the curve is still rising
  at epoch 6. This is itself evidence that the recipe is data-limited: it can use more data before it saturates.
