# cons-d6-1: sentinel hygiene for a5/a6/a7 (idea d-6)

Parent: cons-level-1 (gru_innov 2x128, AR(1) innovations + 3 event bits, wmse + level loss 0.5, 6 epochs, seed 2).
Worktree base: ae2e444. Commit: 3046e8a. Arm: conservative. Operator: mutation.

## Stage 0 (CPU, features only, plus train labels on the 256 internal-val seqs)
Script: runs/cons-d6-1/stage0/stage0.py (feature part). The GPU variant stage0_gpu.py produced the val preds once GPU 0 was free.
Results: stage0/stage0_feat.json and stage0/stage0_wp_{parent,child}.json.

**Which columns carry the sentinel.** The value -5.1993 appears in more than 0.1% of rows only in a5/a6/a7:
- train: 12.8 / 12.4 / 36.4% of rows
- vault: 10.5 / 17.0 / 42.7% of rows

i0_dv0-3, i1_dv*, a0-a4 and a few i1_p/dp columns reach the floor in fewer than 0.005% of rows (the share rounds to 0.0000). They are left alone, which makes the sentinel span the contiguous cols 109:112.

**Innovation statistics, with the parent's AR(1) constants.** Sampled seqs: 512 train, 512 vault.

| col | share of \|e\|>2 from sentinel toggles (train / vault) | frac \|e\|>2 | toggle rate (train) | parent phi / sigma | refit phi / c / sigma (non-sentinel pairs) |
|---|---|---|---|---|---|
| a5 | 1.000 / 1.000 | 7.5% | 9.5% | 0.682 / 1.447 | 0.972 / 0.045 / 0.116 |
| a6 | 1.000 / 1.000 | 7.8% | 15.1% | 0.575 / 1.587 | 0.943 / 0.059 / 0.111 |
| a7 | 1.000 / 1.000 | 7.0% | 23.6% | 0.587 / 2.333 | 0.893 / 0.163 / 0.151 |

- Every |e| > 2 in these columns is a sentinel toggle. The |e| >= 5 clip almost never fires: with the inflated sigma, a toggle gives |e| of about 2.3-4.
- On non-sentinel transitions the true innovation sigma is 12-15x smaller than the one the parent uses. So the real a5-a7 innovations reach the parent GRU compressed about 12x. The brief estimated 1.5-2.3x. That figure compared against other columns, not against the refit.
- Gate: the toggle share is 100%, far above the 30% threshold, so stage 1 went ahead.

**Toggle-row WP (internal val, parent preds).** The parent's checkpoint was run batched on GPU. Its val_wp is 0.438105, which matches train_meta.

| subset | row share | WP near toggle | WP other rows | gap |
|---|---|---|---|---|
| within +-5 steps of an a5/a7 toggle | 78.2% | 0.4487 | 0.3595 | +0.089 |
| within the 5 steps after a toggle | 69.9% | 0.4487 | 0.3959 | +0.053 |
| a5 toggles only, +-5 | 43.3% | 0.4913 | 0.3758 | |
| a7 toggles only, +-5 | 73.3% | 0.4359 | 0.4399 | |
| a5 sentinel rows vs non-sentinel | 13.7% | 0.524 | 0.419 | |

- The gap is large but **positive**: rows near toggles are easier, not worse. This matches the lens-d note that a5-sentinel rows score higher.
- So the WP view does not support the reading that the parent is hurt near toggles. The gate passed only on the clip-share criterion.

## What changed (stage 1)
All changes are behind cfg `"sentinel": true`. With the flag off the parent behaviour is bit-identical: `fit_ar1(sentinel=False)` reproduces cons-level-1's phi/c/inv_sigma exactly (max diff 0.0, stage0/check_consts.py).

- `src/features.py`: `SENT_SPAN = (109, 112)`, `SENT_THR = -5.19`.
  - `fit_ar1(..., sentinel=True)` refits the span columns on pairs where neither row is a sentinel, using weighted sums. The other columns are unchanged.
  - The reference functions `sentinel_fill_np` and `innovations_np(sentinel=True)` are row loops, used by the test.
- `src/models/gru_innov.py`: `InnovGRU(sentinel=True)` builds the per-row input in four steps:
  - s_j = (x_j <= -5.19) for j in a5/a6/a7.
  - x~_j = the last non-sentinel value, 0 before the first one. It is computed with cummax + gather and carried across chunks through the existing prev-row state, which now holds the filled row.
  - x~ replaces x in the raw slot.
  - e is computed on x~ with the refit constants and zeroed on sentinel rows.
  - The s bits are appended after the event bits and are also set on the first row. GRU input goes from 227 to 230. The event bits are unaffected, because their span (cols 0-74) does not touch 109-111.
- `src/solution_innov_fast.py`: the same front-end in 4 numpy calls per row, enabled when input_constants.json has `sentinel_span`:
  - `less_equal` into a bool buffer
  - `copyto(x_slot[109:112], prev_x_slot[109:112], where=s)`
  - `copyto(e_slot, 0, where=s)`
  - `copyto(sbit_slot, s)`
  - On a sequence reset, the filled value is 0 where s holds.
- `src/fast_innov.py`: `read_core`/`pack`/`leanify` take `n_extra`, and the extra first-layer columns after the event cells are kept in order. The seed-ensemble `main()` reads `n_extra` from `sentinel_span`.
- `tests/test_gru_innov.py` runs both modes and passes:
  - sentinel mode picks sequences with sentinels in the first 400 rows
  - the torch front-end matches the numpy row-loop reference (max diff 0.0)
  - chunked vs full forward: 0.0
  - exported ONNX row-by-row vs torch: 2.4e-7
- Config: the parent's config plus `"sentinel": true`. Seed, schedule, loss and internal val are unchanged.

## Training curve (internal val, 256 fold-0 train seqs; same-seed parent in brackets)
| epoch | loss | val_wp | parent val_wp |
|---|---|---|---|
| 1 | 2.1699 | 0.40822 | 0.41005 |
| 2 | 2.0437 | 0.42472 | 0.42516 |
| 3 | 2.0186 | 0.43130 | 0.43194 |
| 4 | 2.0010 | 0.43416 | 0.43584 |
| 5 | 1.9810 | 0.43732 | 0.43773 |
| 6 | 1.9739 | 0.43735 | 0.43810 |

- The best epoch is 6, which is the one kept.
- Internal val is at or slightly below the parent at every epoch: -0.0008 at epoch 6, inside internal-val noise (L-15).
- The training loss is a little lower than the parent's from epoch 1 onward.
- On the toggle split of internal val the child gives: near-toggle 0.4486 (parent 0.4487); other rows 0.3547 (parent 0.3595); a5-sentinel rows 0.5244 (parent 0.5242).
- I see no sign of a gain on internal val. Search and masked search, from the orchestrator, decide.

## Runtime
**Training.** fit took 487 s, about 70 s/epoch against the parent's 48 s.
- Most of the difference is probably node load: a CPU-only stage-0 torch prediction job of mine was running at the same time, and the load average was about 25.
- The extra front-end ops (cummax/gather on 3 columns) are negligible on GPU.
- Predicting search and vault took 21 s.

**Parity.** Row-by-row ONNX on search seq 0 vs the batched GPU preds: max abs diff 1.35e-5 (tolerance 2e-3).

**Inference self-check** (infer image, search seq 0, determinism on, 1 thread, same session, node load about 25):

| submission | us/row runs |
|---|---|
| child, trained (`logs/selfcheck.json`, `logs/selfcheck_b.json`) | 79.7, 81.6 |
| child front-end with random weights (`stage0/timing_sub`) | 84.9, 84.5 |
| parent cons-level-1 (`logs/selfcheck_parent_{a,b,c,d}.json`) | 79.3, 78.8, 77.5, 75.6 |

- All runs were deterministic, with no errors and peak RSS about 110 MB.
- On average the child costs about +4.9 us/row here over a parent mean of 77.8. The parent's reference figure is 30.7 us/row, a ratio of about 2.5x.
- That projects to about +2 us/row on the reference node, i.e. about 33 us/row, within the 49 us/row budget. The cost is about 1.2 us per added numpy call here, in line with L-8.
- Artifact: model.onnx 0.95 MB + input_constants.json + solution.py.

## Surprises / notes
- The sigma inflation is much larger than the brief estimated: 12-15x against the refit, not 1.5-2.3x. Before this change, the real a5-a7 innovations were essentially invisible next to the toggle spikes.
- The toggle-row WP gap is positive (+0.05 to +0.09). The parent already does better near sentinel toggles, so "hurt near toggles" is not supported.
- The cleaner a5-a7 inputs did not move internal val. That suggests the GRU already extracted what it needed from the raw sentinel levels, or that a5-a7 innovations carry little target information.
- A stale CPU prediction job from stage 0 (started before the GPU was free) may still write stage0/parent_val_preds.npy and stage0/stage0_wp.json. They duplicate stage0_wp_parent.json, computed on CPU instead of GPU.
- stage0/timing_sub is a random-weight export used only for timing. It is not a submission.
