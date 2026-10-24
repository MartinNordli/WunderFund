# Lessons (written by the reviewer; cite by id)

Format: `### L-<n>: <generalized rule>`, then run(s), isolated causal change, measured delta in units of
noise_std with CI, and scope/caveats. Merge or discard duplicates.

### L-1: Batched GPU prediction must run in strict fp32 (TF32 off for both cuda.matmul and cuDNN) to match the row-by-row ONNX CPU path; training may keep TF32
- Runs: baseline-gru-s0/-s1/-s2 (setup baseline). Evidence: eval/PARITY.md section 2 and the runs' score.json.
- Isolated causal change: src/train.py predict() disables torch.backends.cuda.matmul.allow_tf32 and
  torch.backends.cudnn.allow_tf32 during prediction (diff da17cfc..4a03938, the only src/ change). Weights unchanged.
- Measured: row-by-row parity max abs diff 1.2e-3 with TF32 (reported in PARITY.md; that run was not kept) vs
  8.1e-6 to 9.7e-6 with fp32 across the 3 seeds. 1.2e-3 is 60% of the 2e-3 tolerance and is likely to be larger for deeper
  or wider models (not measured). The search-score effect was not measured (no TF32 preds were scored), so there is no delta in
  noise_std units.
- Scope/caveats: applies to every family whose prediction uses GPU matmul/conv (GRU, attention, conv) over 20k-step
  sequences. Keep the toggle inside predict() (also used for val/best-epoch scoring). Use try/finally so that an
  exception does not leave TF32 off for the rest of training. A parity diff near 1e-3 on a new run first suggests a
  precision mismatch, not a causality bug.
