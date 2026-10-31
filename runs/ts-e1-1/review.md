# Review: ts-e1-1 (idea e-1, BatchEnsemble K=4 on the stock GRU batch axis)

Parent cons-level-1 (ae2e444), code 8f5ebf0 (exp/ts-e1-1). Not a new best, so no verification reruns.
Verdict: **accept_with_caveat**. Lesson: L-20 extended (shared-weight route closed).

## Audit checklist
1. **Idea match: OK.** `src/models/gru_innov_be.py` implements e-1 as written. K=4 members share all GRU
   weights. Layer 1 has a per-member input scale `s_in` (227) plus K one-hot columns as the per-member gate bias.
   Between the layers there is a per-member `s_hid` (128). Each member has its own Linear(128->2) head, and the
   prediction is the mean of the heads. Fast weights use random-sign init 1 +- 0.5, and everything is trainable.
   Training tiles each batch member-major on the batch axis. The ONNX graph is 5 nodes (GRU(4) -> Mul -> GRU(4)
   -> Reshape -> Gemm with heads/K and the mean bias). Loss, lr, OneCycle, epochs, seed, batch and grad clip
   match the parent config. The config differs only in `model` and the `be_*` keys.
2. **Leakage: none found.** The GRU is unidirectional, and the front-end is the parent's causal AR(1)
   innovation + event bits (previous row only). The AR(1) constants come from the inherited
   `InnovGRU.fit_constants(X, train_idx)`, so they are fitted on train only. Internal val is the parent's 256
   fold-0 train sequences. Nothing is fitted on search/vault, and they are only predicted. seq_ix is used only
   to reset state, as in the parent.
3. **Label access: clean.** The diff ae2e444..8f5ebf0 has no reference to the secure dir, eval/, data/splits/,
   search_y/vault_y, vault_mask or WF_LABELS, and neither do the run logs or timing/*.py.
4. **Scorer and constraints.** score.json is present: parity_max_abs_diff 7.7e-6 (tol 2e-3), deterministic
   true, artifact 0.86 MB zip, peak 142 MB. `submission/solution.py` is byte-identical to
   `src/solution_innov_be.py` at 8f5ebf0, and model.onnx is built by `write_onnx` straight from the trained
   weights, so parity covers the same code path. **constraints_ok = false** (107 us/row, 5916 s projected).
   That number was measured on the loaded 6248R node (load ~17). The parent measured 30.7 us/row on the old
   node and 65-75 here. So the failure is a node artifact, but deployability is not proven either.
5. **Timing ratio: credible as a ratio.** `timing/ab.py` interleaves A/B in one process pinned to one CPU and
   alternates the order per rep. It gives 1.483 (trained, per-rep 1.481-1.487) and 1.497 (random weights), in
   line with the probe-jax "batch K ~1.5x" note. Caveats: it was measured on the 6248R (1 MB L2/core, while the
   0.96 MB of weights sits at that knee), not on the scorer-class CPU, and under heavy load. 1.483 x 30.7 =
   45.5 us/row leaves only ~7% headroom to 49. This is unverified, but moot after the kill.
6. **Gradient accumulation over 2 member groups: exactly equivalent (verified analytically).** Members share
   y and mask, so a 2-member group's wmse denominator is 2W and the all-member one is 4W. Then
   sum_g (2/4) * S_g/(2W) = (S_1+S_2)/(4W). `within_seq_loss` works per (row, target) over T and is also divided
   by the same wsum, so it is linear in rows too. Clipping runs once after both backward passes, and there is no
   dropout or RNG in the forward. The logged loss is the same sum. The implementer's unit test
   (tests/test_gru_innov_be.py) covers the same identity. The only side effect is fp nondeterminism of cuDNN.
7. **Significance.** search 0.44013 vs 0.43978: +0.0003, CI [-0.0020, +0.0026], gain_norm 0.30, not
   significant. masked +0.0005. Per unit 0.125/0.241/0.469/0.657: -0.0011/-0.0042/-0.0006/+0.0030. Below the
   e-1 kill line (+0.002), so the kill is correct.

## Interpretation
The members stay diverse (pairwise rms 0.111 vs 0.141 for independent seeds), and averaging recovers +0.0030 on
internal val. But each shared-weight member is about 0.0026 below the solo parent, so the net is about zero. This
is the same zero-sum as the shrunk 2x96 pair and the starved MIMO K=3 (L-20, L-18).

## Caveats
- One seed (s2), and internal-val decompositions are noisy (L-15).
- Runtime is not verified on a scorer-class CPU (see 4-5).
- Loss-on-mean (`be_loss "mean"`) and other init sd were not tried. Given the member/average decomposition, they
  are unlikely to change the sign.
