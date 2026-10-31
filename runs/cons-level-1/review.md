# Review: cons-level-1 (idea d-3, level-decoupled loss, lambda 0.5, seed 2)

Reviewer, 2026-10-31. Parent cons-ep6-1 (6a73f0a). Code ae2e444 (exp/cons-level-1, base acdd9be = exp/speed-1).
Siblings reviewed together: cons-level-2 (s0, lambda 0.5, parent cons-ep6-2), cons-level-3 (s2, lambda 1.0).
Verdict: **accept_with_caveat**. Lessons: L-17 (main), L-13, L-4, L-9.

## Audit checklist
1. Idea match: OK.
   - `git diff acdd9be ae2e444 -- src/` touches only src/train.py (+ tests/test_level_loss.py).
     `loss_fn(..., level_lambda)` adds `within_seq_loss`: for each (sequence, target), the w-weighted means
     ybar and fbar are taken over the supervised rows (w = mask(s >= 99) * |clip y| * finite). The added term is
     lambda * sum w ((y - ybar) - (pred - fbar))^2 / sum w. That is the d-3 idea as stated in the hypothesis.
   - Config diff vs cons-ep6-1 is `level_lambda: 0.5` only (window null = whole 20k-step sequences, so the mean
     is the per-sequence mean).
   - The parent ran on 6a73f0a, and this run on acdd9be + the hook. I checked the training path between the two
     (`git diff 6a73f0a acdd9be -- src/train.py src/data.py src/main.py src/features.py`). It adds a NaN-target
     guard (a no-op on train, which has 0 NaN), the ConcatSeqs/full_labels path (inactive: no `full_labels` key),
     and `fit_ar1` returns idx (logging only). The training trajectory is therefore equivalent. Confirmed by
     identical n_seqs/n_pairs of the input constants and per-epoch time (48 s).
2. Leakage: none found.
   - The within-sequence term uses the sequence mean of y over all rows, including future rows. But it is only a
     training-loss term: it changes the target the causal model is fitted to, not its inputs. The model is the
     unchanged unidirectional 2-layer GRU, and the gradient through fbar only reaches parameters of the causal
     predictions. No statistic computed from y or from a whole sequence enters the forward pass.
   - Inference: submission/solution.py is byte-identical to src/solution_innov_fast.py at ae2e444 (md5 0e77f85f,
     the same file as every other fast-path run). It is row-by-row, uses only the previous row's x for the
     innovation, and resets state on a new seq_ix. seq_ix is used only for the state reset, never as a feature.
   - The AR(1) constants were fitted on 512 train sequences (internal val excluded, as in L-7).
   - Epoch selection uses the 256 fold-0 internal-val train sequences only.
3. Label access: none.
   - The diff has no reference to the sealed directory, eval/, data/splits/, search_y or vault_y. The only
     WF_LABELS code is the inherited, inactive full_labels path.
   - Logs: the only eval/ reference is the standard feature-only self-check eval/run_solution.py in launch.log.
4. Scorer and constraints: OK.
   - score.json is present: constraints_ok true, parity_max_abs_diff 8.5e-6 (tolerance 2e-3), 30.7 us/row,
     runtime 1694 s projected, 0.84 MB, zip 0.88 MB.
   - check_rowbyrow deterministic=true, no errors. The ONNX graph is the same size as the parent's fast path
     (947,906 B), so the timing is the parent's (this run was timed on the 8470 node, 2026-10-28).
5. Significance (score.json): search 0.43978, delta +0.0011 = gain_norm 0.91, paired chain CI
   [-0.0005, +0.0026] (sd 0.0008), significant=false.
   - Masked 0.5580 (+0.0014), vault_mix +0.0013.
   - Per unit (0.125/0.241/0.469/0.657): +0.0033 / +0.0033 / +0.0023 / -0.0011.
   - Internal val 0.4381 vs 0.4360, above the parent at every epoch. Best epoch 6, the annealed final checkpoint.
   - Hypothesis kill line (masked >= +0.002 without losing > 0.004 all-rows): masked +0.0014 misses it.

## Siblings
- cons-level-2 (s0, lambda 0.5) vs cons-ep6-2: +0.0005 [-0.0006, +0.0016], masked +0.0008. Best epoch 6.
- cons-level-3 (s2, lambda 1.0) vs cons-ep6-1: +0.0006 [-0.0015, +0.0027], masked +0.0021. **Best epoch 5, not 6**:
  internal val 0.436535 (ep 5) vs 0.436520 (ep 6), a 1.5e-5 tie broken by the strict `>`. So cons-level-3 exports
  the epoch-5 checkpoint (OneCycle LR about 7% of peak at the end of epoch 5), not the annealed final one. L-17
  calls all three "annealed final checkpoint". I added a scope note to L-17. The effect on the lambda 0.5 vs 1.0
  comparison is within noise.

## Caveats
- One seed per arm, every CI covers 0. The positive sign in 3/3 runs (2 of them on seed 2 with the same parent)
  is what L-17 uses to make level loss the default. It is a default by cost (0 us/row, ~0 training time), not a
  measured gain.
- It is the current default parent for gru_innov children. Its search score (0.43978) equals the current best
  xo-lvwd-1 (0.43986) within noise and costs 24% less training time.
