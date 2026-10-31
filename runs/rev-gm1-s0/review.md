# Review: rev-gm1-s0

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept**. Lessons: L-5, L-9.

Seed-0 rerun of cons-gm1-1 (gm-1 wmse loss), config-only, code 5e0f98e. Parent baseline-gru-v2-s0 (same seed).
- Idea match: config diff loss mse -> wmse only; src identical to cons-gm1-1.
- Leakage: none (raw 2x128 GRU, unchanged inference; solution.py md5 73c2788b, deterministic).
- Label access: none (diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py).
- Scorer/constraints: constraints_ok true, parity 1.8e-5, 32.5 us/row, 1280 s, 0.68 MB.
- Significance: 0.43125, +0.0207 vs baseline-gru-v2-s0, CI [+0.0150, +0.0262], significant; masked +0.0179.
  Confirms L-5 (already cited there, with rev-gm1-s1 and the 3-seed mean +0.0188). No new lesson.
