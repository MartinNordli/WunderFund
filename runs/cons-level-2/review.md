# Review: cons-level-2

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept_with_caveat**. Lessons: L-17, L-13, L-4.

Verification seed (s0) of cons-level-1: idea d-3, lambda 0.5, parent cons-ep6-2, code ae2e444.
Full audit in runs/cons-level-1/review.md (same commit, same hook).
- Idea match: config diff vs cons-ep6-2 is `level_lambda: 0.5` only; src as audited for cons-level-1.
- Leakage: none. The level term is a training loss only (sequence means of y enter the loss, never the inputs).
  submission/solution.py is the shared fast path (md5 0e77f85f, row-by-row, state reset on seq_ix only, previous-row innovations); check_rowbyrow deterministic=true, no errors.
- Label access: none (diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py).
- Scorer/constraints: score.json present, constraints_ok true, parity 9.8e-6, 30.9 us/row, 1707 s, 0.84 MB.
- Significance: 0.43776, +0.0005 vs cons-ep6-2, CI [-0.0006, +0.0016], gain_norm 0.45, not significant. Masked
  +0.0008, units +0.0024 / +0.0031 / +0.0003 / -0.0001. Best epoch 6 (annealed), internal val 0.4363 vs 0.4351.
- Caveat: one seed, within noise; counted in the L-17 pooled level-loss estimate (+0.0007 +- 0.0004).
