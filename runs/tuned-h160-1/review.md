# Review: tuned-h160-1

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept_with_caveat**. Lessons: L-20, L-4, L-9.

Capacity fork (tuned_specialist, plateau): gru_innov hidden 128 -> 160, 6 epochs, seed 2. Parent cons-ep6-1,
code e35228c (config-only commit on acdd9be).
- Idea match: config diff hidden 128 -> 160 only.
- Leakage: none. submission/solution.py is the shared fast path (md5 0e77f85f, row-by-row, state reset on seq_ix only, previous-row innovations); check_rowbyrow deterministic=true, no errors.
- Label access: none (diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py).
- Scorer/constraints: constraints_ok true, parity 7.1e-6, 39.5 us/row (+8.8 over the 2x128 fast path; inside the
  49 us budget), 2177 s, 1.21 MB.
- Significance: 0.43946, +0.0007 vs cons-ep6-1, CI [-0.0014, +0.0028], gain_norm 0.63, not significant. Masked
  +0.0025 (largest single-model masked gain of round 2, no CI); units +0.0047 / -0.0037 / +0.0006 / +0.0013;
  internal val 0.4361 vs 0.4360. Within noise; one seed. See L-20.
