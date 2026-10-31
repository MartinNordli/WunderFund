# Review: cons-futy-1

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept_with_caveat**. Lessons: L-19, L-12, L-4.

Idea b-futy (brief D1): training-only future-target aux heads (horizons 25/50/100/200, aux_weight 0.5) on the
top GRU state. Parent cons-ep6-1 (6 epochs, seed 2), code bdfc73e (base acdd9be).
- Idea match: OK. StackedGRU.encode split out; InnovGRU builds aux_head = Linear(H, 2*4) after the trunk (trunk
  init and RNG unchanged); aux loss = mean over h of wmse(aux_h[s], clip y[s+h]). Config adds aux_horizons and
  aux_weight only.
- Leakage: none at inference. The aux targets are future train labels, but they are loss targets only; the trunk
  stays a causal unidirectional GRU and StepWrapper exports only self.gru (aux head dropped, graph and
  solution.py unchanged). submission/solution.py is the shared fast path (md5 0e77f85f, row-by-row, state reset on seq_ix only, previous-row innovations); check_rowbyrow deterministic=true, no errors.
- Label access: none (diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py).
- Scorer/constraints: constraints_ok true, parity 1.0e-5, 33.6 us/row, 1851 s, 0.84 MB.
- Significance: 0.43848, -0.0003 vs cons-ep6-1, CI [-0.0016, +0.0011], gain_norm -0.23. Masked +0.0002, vault_mix
  +0.0002; units +0.0016 / +0.0015 / -0.0014 / -0.0008; internal val 0.4356 vs 0.4360 (ep 6 both). Null, killed.
- This is the test L-12 proposed (aux head on the future-price component); it is null. L-12 updated, L-19 added.
