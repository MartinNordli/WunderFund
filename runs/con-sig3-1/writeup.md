# con-sig3-1: sig-3 epoch-preserving time-compression augmentation

Parent: cons-gm1-2 (2x128 GRU, raw features, wmse + 0.1 pooled weighted-Pearson aux, 8 epochs, bs 32, seed 2).
Idea sig-3, operator mutation, arm contrarian, split_v2. git_ref f0d54a6 on exp/con-sig3-1.

## What changed and why
The only change is a training-time augmentation. Loss, trunk, schedule, seed and inference are the parent's
(L-6: the parent's 0.1 Pearson aux is kept as is, so the augmentation is the only change).
- `src/data.py`:
  - `event_rows(X)` marks a row as an event when any of these columns differs from the previous row: i0 price
    vector (0-21), i0 trade group (44-51), i1 price vector (52-73) or i1 trade group (96-103). A row where only
    volumes or a0-a7 change counts as quiet.
  - `thin_batch` draws q ~ U(0, 0.5) per sequence and deletes each quiet row at step >= 99 with probability q.
    All warm-up rows 0-98 and every event row are kept. I chose to keep the warm-up whole (the idea's first
    option), so compacted index >= 99 is exactly the set of kept required rows.
  - Kept rows are compacted in their original order with their own labels. The batch is right-padded with
    zeros to its longest kept length and returns a `valid` mask.
  - A deleted row repeats its predecessor's event columns, so the change pattern of the kept rows is exactly
    the original one. Only the quiet stretches between events get shorter.
  - `BatchLoader(thin_q=...)` applies the thinning in its prefetch thread and yields (X, y, start, valid).
    A fresh draw is made for every batch, so the thinning is resampled every epoch.
- `src/train.py`: loss mask = (index >= 99) AND valid, so padding and deleted rows never get a loss. The GRU
  runs over the compacted, right-padded batch as one cuDNN call. Its state is continuous over the kept rows,
  and it is causal, so the padding cannot affect the outputs on valid rows.
- Config: `"thin_q": 0.5` (the key defaults to off, so other configs behave as before). Internal val and all
  predictions use full, unthinned sequences.
- Caveat in the implementation: the thinning draws come from the loader's shuffle RNG. So batch order matches
  the parent in epoch 1 but differs from epoch 2 on. This is ordinary seed-level noise added on top of the
  augmentation; the same seed still gives the same run.
- `tests/test_thin.py` checks, on synthetic data and on 2 real train sequences, that:
  - warm-up rows and event rows are never deleted;
  - kept rows keep their own (X, y) in their original order;
  - the event pattern after compaction equals the original one on kept rows;
  - padding is masked.
  It passes.

## Probes
- Event share on rows 99+ (`scripts/explore/sig3_quiet_share.py`, 128 random seqs per split, features only):
  - train: any event 0.572 (q10 0.22, median 0.59, q90 0.87); i0 price 0.22, i0 trade 0.34, i1 price 0.11,
    i1 trade 0.30.
  - vault: any event 0.622 (q10 0.46, median 0.60, q90 0.84).
  - So about 43% of train rows are quiet. With E[q] = 0.25, about 11% of rows are deleted on average (0-21%
    per sequence), and the event share per step rises from about 0.57 to about 0.64. That is in the vault range.
- The probe stage (64 seqs, 1 epoch) ran end to end in 12 s with loss 2.12 (parent probe: 2.15).

## Training curve (internal val: the first 256 fold-0 train seqs, all required rows; internal monitoring only)
| epoch | parent cons-gm1-2 | con-sig3-1 | sec/epoch |
|---|---|---|---|
| 1 | 0.3834 | 0.3821 | 469 (cold page cache) |
| 2 | 0.4079 | 0.4082 | 111 |
| 3 | 0.4130 | 0.4149 | 111 |
| 4 | 0.4215 | 0.4231 | 114 |
| 5 | 0.4254 | 0.4229 | 118 |
| 6 | 0.4252 | 0.4257 | 112 |
| 7 | 0.4265 | 0.4264 | 111 |
| 8 | 0.4265 | 0.4265 | 109 |
The best epoch is 8, as in the parent.

## Internal-val breakdown vs parent (same 256 internal-val seqs, train labels; labelled internal val)
This uses `scripts/explore/sig3_val_breakdown.py`, which is agg-sig2-1's script with only the run ids changed.
- Activity = the count of i0 price changes over the last 1000 steps.
- The vault-activity-reweighted score reweights val rows so their activity-quintile mix matches vault's. The
  mix comes from vault features only.
- Output: runs/con-sig3-1/logs/val_breakdown.json.

| slice | parent | child | diff |
|---|---|---|---|
| overall | 0.42648 | 0.42647 | -0.00001 (paired seq-bootstrap SE 0.00086) |
| act q0 (lowest) | 0.33572 | 0.33632 | +0.00060 |
| act q1 | 0.38552 | 0.38604 | +0.00052 |
| act q2 | 0.41617 | 0.41456 | -0.00161 |
| act q3 | 0.47063 | 0.47066 | +0.00003 |
| act q4 (highest) | 0.53641 | 0.53713 | +0.00073 |
| vault-activity-reweighted | 0.45251 | 0.45256 | +0.00005 |
| since last i0 price change 0 | 0.49457 | 0.49573 | +0.00115 |
| since 1-4 | 0.47252 | 0.47261 | +0.00009 |
| since 5-29 | 0.43598 | 0.43516 | -0.00082 |
| since 30-99 | 0.40160 | 0.40074 | -0.00086 |
| since >= 100 | 0.35675 | 0.35807 | +0.00131 |

Vault's quintile shares on the val edges are 0.118 / 0.126 / 0.153 / 0.244 / 0.358, so vault is weighted
towards the active quintiles. On internal val, every slice is within +-0.0016 of the parent, and the
reweighted gain (+0.00005) is far below the idea's +0.005 kill line. Search and masked search come from
bin/score (orchestrator).

## Runtime
- Fit: 1265 s. Epoch 1 took 469 s on a cold page cache; epochs 2-8 took about 111 s each, versus 48 s for the parent.
  - The extra time is CPU work in the loader thread, not the GPU.
    - `scripts/explore/sig3_time_thin.py`: reading a 32-seq batch takes 0.16 s and `thin_batch` 0.30 s, so the
      loader needs about 0.47 s per batch, against about 0.16 s of GPU work.
    - `scripts/explore/sig3_bench_varlen.py`: a varying sequence length per batch does not slow the cuDNN GRU
      (fwd+bwd about 0.2 s for fixed T and for varying T).
  - An agg-sig2-1 CPU job ran on the same 8 CPUs at the time (load average about 18-22).
  - If this direction is reused, vectorise `thin_batch`: use contiguous column slices instead of a 60-column
    fancy index, and one gather instead of the per-sequence loop.
- Predicting search and vault took 16 s. Inference is unchanged from the parent: the selfcheck (infer image,
  search seq 0, 1 worker, warm) gives 33.8 us/row, deterministic, no errors, peak RSS 104 MB, model.onnx 0.77 MB.

## Surprises
- The augmentation is close to a no-op on internal val. The final checkpoint matches the parent to 1e-5
  overall and within +-0.0016 in every activity quintile and every time-since-last-change bin.
- The vault-activity-reweighted score does not move either. Thinning about 11% of rows (max 21%) changes the
  per-step event rate by only about +0.07. The GRU apparently already handles step-clock differences of that
  size, or it reads activity from the price/trade levels rather than from step counts.
- Stronger compression (a larger q_max) is the only
  untested way to rescue the idea, but internal val gives no sign of a trend to extrapolate.
