# Review: cons-wd-1

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept_with_caveat**. Lessons: L-19, L-16, L-4.

L-9 early-peak follow-up: AdamW weight_decay 0 -> 0.1, 8 epochs, seed 2. Parent xo-gm1-sig4-1, code 6a73f0a
(same commit as the parent: config-only).
- Idea match: OK. Config diff is weight_decay 0.0 -> 0.1 only; src identical.
- Leakage: none. submission/solution.py is the 6a73f0a gru_innov path (md5 3ffee4a9, row-by-row, causal numpy front-end); check_rowbyrow deterministic=true, no errors.
- Label access: none (diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py).
- Scorer/constraints: constraints_ok true, parity 8.3e-6, 45.8 us/row (old non-fast path, under the 49 us
  budget), 1805 s, 0.84 MB.
- Significance: 0.43869, -0.0001 vs parent, CI [-0.0005, +0.0002], paired sd 0.00016, gain_norm -0.13. Masked
  -0.0001. Best epoch 5 in both, internal val equal to 4 decimals (0.4358).
- Reading: the paired sd is near the EMA lower bound (L-4, L-16): wd 0.1 at lr 1e-3 barely moves the function.
  It does not delay the epoch-5 peak. Null.
