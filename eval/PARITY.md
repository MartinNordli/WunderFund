# Metric parity and isolation tests

## 1. Metric parity (2026-10-25, eval/parity_check.py, run once in envs/infer.sif with labels bound)

Reference: the organizers' starter `utils.py` (`weighted_pearson`, `GlobalAccumulator`) and the published
baseline score. Real-data case: the organizers' `baseline.onnx`, run row by row by `eval/run_solution.py`
(platform callback loop, competition image) over all 1,873 valid sequences, scored with the official
`is_scored` mask.

| quantity | value |
|---|---|
| published baseline score | 0.617052 |
| official `GlobalAccumulator` | 0.6170522890223766 |
| official `weighted_pearson` (in-memory reference from METRIC.md) | 0.6170522890223763 |
| ours `metric.global_wp` | 0.6170522890223763 (abs diff 0.0) |
| ours `metric.seq_stats` + `score_from_stats` (bootstrap path) | 0.6170522890223749 (abs diff 1.4e-15) |
| per target (t0, t1) | 0.587913, 0.646192 |
| rows scored | 3,528,273 of 37,274,573 required rows (9.47%) |

Synthetic edge cases (official vs ours): gaussian, heavy tails beyond the clip, constant prediction (0),
all-zero targets (0), 90% zero targets, perfect, negated, prediction scaled by 1e-6. Max abs diff **0.0**.
Stats path vs exact on a random 50-sequence subset: 1.3e-15.

**Verdict: parity verified.**

## 2. Prediction-path parity (scorer, every run)
`bin/score` runs the candidate's `submission/solution.py` row by row in the competition image, pinned to one
CPU, on 4 randomly chosen search or vault sequences. It compares the result with the stored batched
predictions (tolerance 2e-3 max abs diff on required rows) and reruns one sequence in a fresh model to check
determinism. GRU baseline: max abs diff 9.7e-6 (with fp32 batched prediction; TF32 gave 1.2e-3, so
`src/train.py:predict` disables TF32).

## 3. Isolation test
(filled in below after the test)
