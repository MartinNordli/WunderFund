# Review: full-xo-1f

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept_with_caveat**. Lessons: L-14.

Re-export of full-xo-1 with the fast gru_innov inference path (052f728, exp/speed-1). No retraining.
- Same weights: ckpt/model.pt md5 2e9d4bae identical to full-xo-1; ci_vs_parent mean/lo/hi 0.0, so the scored
  preds are identical.
- Inference: submission/solution.py is the shared fast path (md5 0e77f85f, row-by-row, state reset on seq_ix only, previous-row innovations); check_rowbyrow deterministic=true, no errors; parity 1.3e-5; 33.1 us/row, 1826 s projected, 0.84 MB, zip 0.88 MB.
- LB: 0.65102 (+0.0039 vs xo-gm1-sig4-1), inside the time limit (26 min platform wall time, L-14 correction).
- Scores: search and vault are in-sample (full-data training); never use them for selection.
- Verdict: legal, deterministic and correctly packaged. It is the reference LB point for the full-data retrain
  lever (I-22).
