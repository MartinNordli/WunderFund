# Review: cons-wdrop-1

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept_with_caveat**. Lessons: L-17, L-4.

Idea adj-5: recurrent DropConnect on weight_hh (p 0.25, one mask per minibatch) + locked inter-layer dropout 0.1,
8 epochs, seed 2. Parent xo-gm1-sig4-1, code c146ef7 (base acdd9be).
- Idea match: OK. GRUBlock substitutes F.dropout(weight_hh) into torch._VF.gru with bidirectional=False,
  batch_first=True, only when training; locked dropout uses one mask per sequence over time. Config adds
  weight_drop and locked_drop.
- Leakage: none (unidirectional cuDNN GRU; eval uses the full matrix). submission/solution.py is the shared fast path (md5 0e77f85f, row-by-row, state reset on seq_ix only, previous-row innovations); check_rowbyrow deterministic=true, no errors.
- Label access: none (diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py).
- Scorer/constraints: constraints_ok true, parity 7.6e-6, 30.8 us/row, 1701 s, 0.84 MB.
- Significance: 0.43918, +0.0004 vs parent, CI [-0.0014, +0.0020], gain_norm 0.30. Masked +0.0018. Best epoch
  5 -> 7. Already analysed as the dropout component of the xo-lvwd recipe in L-17 (its measurable job at 8 epochs
  is to postpone the best epoch). No new lesson.
