# Review: cons-level-3

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept_with_caveat**. Lessons: L-17, L-13, L-4.

Lambda arm of d-3: lambda 1.0, seed 2, parent cons-ep6-1, code ae2e444. Full audit in runs/cons-level-1/review.md.
- Idea match: config diff vs cons-ep6-1 is `level_lambda: 1.0` only.
- Leakage: none (training-loss term only). submission/solution.py is the shared fast path (md5 0e77f85f, row-by-row, state reset on seq_ix only, previous-row innovations); check_rowbyrow deterministic=true, no errors.
- Label access: none (diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py).
- Scorer/constraints: constraints_ok true, parity 1.4e-5, 32.4 us/row, 1785 s, 0.84 MB.
- Significance: 0.43931, +0.0006 vs cons-ep6-1, CI [-0.0015, +0.0027], gain_norm 0.50, not significant. Masked
  +0.0021, units +0.0057 / +0.0041 / +0.0016 / -0.0019.
- Finding: best epoch 5, not 6. Internal val 0.436535 (ep 5) vs 0.436520 (ep 6), a tie broken by the strict `>`.
  The exported checkpoint is epoch 5, not the annealed final one that L-17 describes; scope note added to L-17.
  Within noise, lambda 0.5 and 1.0 cannot be told apart.
