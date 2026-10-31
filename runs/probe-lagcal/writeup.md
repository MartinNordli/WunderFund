# probe-lagcal: oracle gate for online per-sequence recalibration with lagged labels

Diagnostic only, CPU only. Parent: cons-level-1. The predictions are its internal-val predictions
(runs/cons-d7-1/stage0/parent_val.npy, shape (256, 20000, 2)). These are the first 256 fold-0 train
sequences in sorted order, and the labels are the matching data/dev/train_y rows (train labels only).
Metric: the eval/metric.py formula (clip ±2, w=|y|), pooled over rows 99..19999, mean over t0 and t1.

## Method
At row s, for each sequence and target, fit y ≈ a + b·p by |y|-weighted least squares on rows 99 ≤ r ≤ s−200.
- Forgetting: exponential, with half-life hl rows.
- Prior toward (0, 1): N0 pseudo-rows that use the global |y|-weighted p moments and the mean weight.
- Output: a + b·p_s.

Scripts:
- lagcal.py runs the main 3×3 grid, the 2-half cross-validation, the per-unit split and the partial correlation.
- lagcal_extra.py compares intercept-only against the full affine fit and varies hl and the lag L.
- lagcal_leak.py splits rows by epoch and runs the event-lag oracle.

## Results (result.json, result_extra.json, result_leak.json)
- Baseline WP of p: 0.4381. By unit group: 0.594 (0.125, 25 seqs), 0.520 (0.241, 32), 0.397 (0.469, 82), 0.299 (0.657, 117).
- Oracle gain at L=200:

| hl \ N0 | 200 | 1000 | 5000 |
|---|---|---|---|
| 500 | +0.043 | **+0.062** | +0.037 |
| 2000 | +0.012 | +0.028 | +0.033 |
| 8000 | −0.007 | +0.006 | +0.017 |

  - Cross-validated choice: both halves pick hl500/N0=1000, with held-out gains +0.079 and +0.047 (mean +0.063).
  - The gain comes almost entirely from the 0.469 and 0.657 groups (+0.094 each). The 0.125 and 0.241 groups get +0.009 and +0.006.
- Partial correlation (|y|-weighted, controlling for p) between the lagged EW residual mean and the current residual: 0.26 (hl500), 0.19 (hl2000), 0.145 (hl8000).
- Extras:
  - Intercept-only recovers almost all of the gain (+0.061 against +0.062), so this is a level shift, not a slope change.
  - hl200 gives +0.077.
  - The gain falls steeply with the lag: L=50 gives +0.138, L=200 +0.062, L=1000 +0.006 and L=2000 +0.0004.

## Leak check (decisive)
Targets are constant within i0 price epochs and look forward in event time (I-9). A label with lag 200 is therefore often the current label itself.
- Share of |y| weight on rows with no i0 price change in (s−200, s]: 1.3%, 2.5%, 14.6% and 15.5% across the four unit groups. The share of rows where y_{s−200} = y_s is 6%, 9%, 23% and 28%.
- Gain from the hl500/N0=1000 oracle on those no-change rows: **+0.427**. On every other row: **+0.004**.
- Event-lag oracle: lagged rows must also have at least K i0 price changes in (r, s]. The gain is +0.016 at K=1, +0.012 at K=3, −0.004 at K=10, −0.007 at K=30 and −0.002 at K=100.

## Verdict: KILL
The +0.06 oracle gain is future-label leakage: the lagged labels are not yet resolved and still carry information from after row s. A deployable lag-200 pseudo-label sees no new price events within an epoch, so it cannot reproduce this. Once the labels are resolved (K ≥ 10 events) the recalibration loses WP. The residual level persistence that is real is already captured by the causal model.

Runtime: each script takes about 1 to 3 minutes on CPU. No GPU, no worktree, no src change.
