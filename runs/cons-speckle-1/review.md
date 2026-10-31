# Review: cons-speckle-1

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept_with_caveat**. Lessons: L-19, L-17, L-18, L-4.

Idea adj-3: training-only speckled input masking (p 0.15 per element of x and e, never the event bits) + whole-
sequence column dropout (0.05) + i1-volume block dropout (0.1). Parent xo-gm1-sig4-1 (8 epochs, seed 2), code
41d0295 (base acdd9be).
- Idea match: OK. InnovGRU.mask_inputs applied only when self.training, after the innovations are computed from
  clean x, with its own torch.Generator so the global RNG and batch order are unchanged. Config adds speckle_p,
  col_drop_p, i1vol_drop_p.
- Leakage: none. Masks are random, label-free and training-only; inference unchanged. submission/solution.py is the shared fast path (md5 0e77f85f, row-by-row, state reset on seq_ix only, previous-row innovations); check_rowbyrow deterministic=true, no errors.
- Label access: none (diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py).
- Scorer/constraints: constraints_ok true, parity 1.5e-5, 30.9 us/row, 1705 s, 0.84 MB.
- Significance: 0.43756, -0.0012 vs xo-gm1-sig4-1, CI [-0.0034, +0.0010], gain_norm -1.11. Masked +0.0002,
  vault_mix -0.0011; units -0.0001 / -0.0015 / -0.0013 / -0.0014 (all negative).
- Finding: best epoch moved 5 -> 7 (internal val 0.4365 vs 0.4358). Under L-17 a later checkpoint is what an
  8-epoch regulariser normally gains from, yet search still fell: the masking costs fit (as SAM in L-18).
  Compared at 8 epochs, not against the 6-epoch default (L-17 rule), so its annealed-budget effect is untested.
