# Review: ens-xo3-1

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **reject**. Lessons: L-20, L-15, L-16.

Packed mean of xo-gm1-sig4-1 + rev-xo-s0 + rev-xo-s1 (3 x gru_innov 2x128, 8 epochs; fast_innov on acdd9be).
Hypothesis: the seed mean gains over the best seed and, packed, fits the runtime budget.
- Idea match: OK (no training; fixed equal-weight mean head).
- Leakage: none (members are train-only fits; nothing fitted on search). submission/solution.py is the shared fast path (md5 0e77f85f, row-by-row, state reset on seq_ix only, previous-row innovations); check_rowbyrow deterministic=true, no errors (packed graph).
- Label access: none (diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py).
- Scorer/constraints: **constraints_ok false**: 140.6 us/row, projected 7757 s > 2700 s, also above the ~65 us/row
  hard failure. This is not the shared-node artefact (L-17): it was timed on 2026-10-28, before the move to the slow 6248R node, and the
  speed menu (runs/speed-1/menu.py) puts 3 cores of 2x128 at 120.7 us/row for the ORT core alone. Parity 8.8e-6,
  deterministic, 2.51 MB.
- Significance: 0.44246, +0.0036 vs the best seed, CI [+0.0015, +0.0055], significant; masked +0.0042.
- Verdict: reject as a deployable candidate (protocol 4.6: a hard-constraint break is invalid whatever its score).
  Its stored preds stay a valid diagnostic: the 3-seed ensemble ceiling used in L-15 and L-16, and the teacher of
  cons-distill-1.
