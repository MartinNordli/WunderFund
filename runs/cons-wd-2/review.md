# Review: cons-wd-2

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept_with_caveat**. Lessons: L-19, L-16, L-4, L-9.

Seed-0 verification of cons-wd-1 (weight_decay 0.1, 8 epochs). Parent rev-xo-s0, code 6a73f0a (config-only).
- Idea match: config diff weight_decay 0.0 -> 0.1 only.
- Leakage: none. submission/solution.py is the 6a73f0a gru_innov path (md5 3ffee4a9, row-by-row, causal numpy front-end); check_rowbyrow deterministic=true, no errors.
- Label access: none (diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py).
- Scorer/constraints: constraints_ok true, parity 1.3e-5, 46.2 us/row (old path), 1821 s, 0.84 MB.
- Significance: 0.43419, +0.0005 vs rev-xo-s0, CI [+0.0001, +0.0009] (paired sd 0.00023), gain_norm 0.40,
  significant=false. Masked +0.0003. Best epoch 5 in both.
- Reading: the CI excludes 0 only because the function barely moved (L-4 lower-bound regime, as cons-ema-1);
  +0.0005 is not worth deploying, and the s2 arm is -0.0001. 2-seed mean +0.0002. Null.
