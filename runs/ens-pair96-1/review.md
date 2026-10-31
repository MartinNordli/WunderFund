# Review: ens-pair96-1

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept_with_caveat**. Lessons: L-20, L-4.

Packed mean of pair96-s2 + pair96-s0 (python -m src.fast_innov on 970f168: one lean graph, shared front-end, mean
head). Hypothesis: beats cons-ep6-1 by >= +0.003 masked at <= 45 us/row.
- Idea match: OK. 970f168 changes only fast_innov.read_core (accepts lean member graphs); no training.
- Leakage: none. Both members are train-only fits; the mean head is a fixed 0.5/0.5 average (no weights fitted on
  search). submission/solution.py is the shared fast path (md5 0e77f85f, row-by-row, state reset on seq_ix only, previous-row innovations); check_rowbyrow deterministic=true, no errors (packed graph).
- Label access: none (diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py).
- Scorer/constraints: constraints_ok true, parity 1.1e-5, 42.0 us/row, 2315 s, 1.06 MB.
- Significance: score.json significant=true, but only vs the weaker member pair96-s2 (+0.0044, CI [+0.0031,
  +0.0058]). Against the 2x128 single cons-ep6-1 it is -0.0002 all-rows (no paired CI) and +0.0015 masked: the
  hypothesis (+0.003 masked) fails. Not a new best. Killed; see L-20.
