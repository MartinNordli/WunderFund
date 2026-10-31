# Review: cons-jlat-1

Reviewer, 2026-10-31 (batch review, no GPU reruns). Verdict: **accept_with_caveat**. Lessons: L-19, L-3, L-4.

Idea d-1: training-only joint (k0, k1) tick-lattice CE aux head for the 0.469 / 0.657 unit groups (lambda 0.3).
Parent cons-ep6-1 (6 epochs, seed 2), code e6f743a (base acdd9be).
- Idea match: OK. src/models/jlat.py: per-sequence unit group from that train sequence's own labels, joint cell
  CE over (2K+1)^2 cells weighted by (|clip y0| + |clip y1|)/2 on rows >= 99; head on layer-2 states, built after
  the trunk; not exported. Config adds jlat_lambda 0.3 only.
- Leakage: none at inference. Unit groups and lattice cells come from the training sequence's labels and are used
  only as aux targets; nothing label-derived reaches the forward pass of the exported core. submission/solution.py is the shared fast path (md5 0e77f85f, row-by-row, state reset on seq_ix only, previous-row innovations); check_rowbyrow deterministic=true, no errors.
- Label access: none. Finding (benign): the jlat.py docstring says unit_groups "mirrors eval/run_eval.py
  seq_units", so the implementer read the scorer code to copy the unit-detection rule. It is a logic copy with no
  import of eval/ and no access to search/vault labels. The extra internal-val per-unit logging uses train labels
  (fold-0 internal val). Otherwise diff and launch logs have no reference to the sealed directory, data/splits/, search_y or vault_y; the only eval/ use is the feature-only self-check eval/run_solution.py.
- Scorer/constraints: constraints_ok true, parity 9.7e-6, 31.5 us/row, 1735 s, 0.84 MB.
- Significance: 0.43776, -0.0010 vs cons-ep6-1, CI [-0.0031, +0.0012], gain_norm -0.86. Masked +0.0002, vault_mix
  -0.0010; units +0.0015 / -0.0055 / -0.0021 / +0.0001 (the targeted 0.469 / 0.657 groups did not gain);
  internal val 0.4346 vs 0.4360. Null, killed. Closes the joint-lattice question left open in L-3.
