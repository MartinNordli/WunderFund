# Review: full-xo-1

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept_with_caveat**. Lessons: L-14, L-18.

LB probe, split_version "full": the xo-gm1-sig4-1 recipe (gru_innov 2x128, wmse, seed 2) with epochs 6, trained on
train (minus the 256-seq internal val) + all search (1070) + all vault (1873) labels, through the human-approved
bin/train_full. Code b89d226. Packaging/legality review only.
- Legality: the full_labels path (src/data.full_train_view, src/main.full_indices) reads labels only from
  $WF_LABELS, fails loudly without it, and refuses `oof`. train_meta.json: train_seqs_by_split train 9281 /
  search 1070 / vault 1873, internal val 256 (train fold-0 only). The AR(1) constants sampled 370 train + 46 search
  + 96 vault sequences (features only; by design). The implementer's smoke test used dummy labels
  (runs/full-xo-1/smoke/make_dummy.py, files since deleted), and its negative test failed loudly on a missing
  label file (stdout.log line 51), as intended. No other label access.
- Inference: submission/solution.py is the 6a73f0a gru_innov path (md5 3ffee4a9, row-by-row, causal numpy front-end); check_rowbyrow deterministic=true, no errors; parity 1.2e-5; 47.1 us/row, 1854 s projected, 0.84 MB. constraints_ok true locally,
  but the LB run TIMED OUT (3720 s). L-14 traces this to a platform outlier (factor ~1.3 normally).
- Scores: search 0.45867 and the sealed vault score are in-sample (trained on those labels); they are not evidence
  and must never enter final selection or any parent choice (is_valid already excludes split "full").
- Verdict: legal and correctly packaged; superseded for submission by full-xo-1f (same weights, fast path).
