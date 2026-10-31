# Review: rev-gm1-s1

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept**. Lessons: L-5, L-9.

Seed-1 rerun of cons-gm1-1 (gm-1 wmse loss), config-only, code 5e0f98e. Parent baseline-gru-v2-s1 (same seed).
- Idea match: config diff loss mse -> wmse only.
- Leakage: none (raw 2x128 GRU, unchanged inference; solution.py md5 73c2788b, deterministic).
- Label access: none (diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py).
- Scorer/constraints: constraints_ok true, parity 1.1e-5, 33.3 us/row, 1314 s, 0.68 MB.
- Significance: 0.42928, +0.0174 vs baseline-gru-v2-s1, CI [+0.0116, +0.0229], significant; masked +0.0157.
  Confirms L-5. No new lesson.
