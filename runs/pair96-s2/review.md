# Review: pair96-s2

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept_with_caveat**. Lessons: L-20, L-4.

b-pair96 member 1: gru_innov hidden 96, 6 epochs, seed 2 (config-only on acdd9be). Parent cons-ep6-1.
- Idea match: config diff hidden 128 -> 96 only.
- Leakage: none. submission/solution.py is the shared fast path (md5 0e77f85f, row-by-row, state reset on seq_ix only, previous-row innovations); check_rowbyrow deterministic=true, no errors.
- Label access: none (diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py).
- Scorer/constraints: constraints_ok true, parity 6.4e-6, 26.6 us/row, 1469 s, 0.53 MB.
- Significance: 0.43418, -0.0046 vs cons-ep6-1, CI [-0.0069, -0.0024] (significant loss), gain_norm -4.0. Masked
  -0.0007; units -0.0017 / -0.0105 / -0.0095 / -0.0014; internal val 0.4311 vs 0.4360. Valid as an ensemble
  member; the shrink penalty is the point of L-20.
