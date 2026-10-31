# Review: xo-lvwd-2 (seed 0)

Reviewer verdict: **accept_with_caveat**. Lesson: L-17. The full audit and results for the pair are in runs/xo-lvwd-1/review.md.

## Audit checklist (seed-0 specifics)
| Check | Finding |
|---|---|
| Idea match / code | Same code as xo-lvwd-1 (430bc1c, run via `env -C wt/xo-lvwd-1`, launch.log). Config differs from xo-lvwd-1 only in seed (0). |
| Mechanisms | Level term in the loss (2.60-2.88 training loss); DropConnect path ran (cuDNN `_VF.gru` warning in stdout); best epoch 8 (base rev-xo-s0: 5). |
| Leakage / label access | None (see xo-lvwd-1). AR(1) constants from 512 train seqs. |
| Constraints | constraints_ok true, parity 8.2e-6, 30.5 us/row, 0.84 MB, deterministic. |

## Caveat on significance
+0.0053 vs rev-xo-s0, CI [+0.0019, +0.0093], is significant. However, +0.0035 of it is reproduced by the 6-epoch schedule
alone at the same seed (cons-ep6-2, L-13): rev-xo-s0's 8-epoch rule picked a mid-LR epoch-5 checkpoint. The
regularisers' own share is about +0.0017 (vs cons-ep6-2, no CI). Internal val does not move (0.4348 vs 0.4350). The search
score (0.43894) equals the current best (0.43883).

## Verification (2026-10-31; details in runs/xo-lvwd-1/review.md and runs/xo-lvwd-2-abl/review.md)
- Ablation xo-lvwd-2-abl (s0, level loss only, 8 epochs): 0.43336 / masked 0.5557, best epoch 6. vs this run: -0.0056
  [-0.0094, -0.0022]. vs rev-xo-s0: -0.0004 / -0.0001. So the s0 gain needs the dropout, and it coincides with the
  dropout moving the pick to the annealed epoch 8. The gain sits in the large units (0.469/0.657), like cons-ep6-2's
  schedule gain. This is the L-13 effect, not a level-loss gain.
- Seed rerun xo-lvwd-1-rs (s1): -0.0001 vs rev-xo-s1. The recipe's +0.0053 here was the largest of three seeds
  (+0.0010 / +0.0053 / -0.0001).
- Verdict unchanged: accept_with_caveat. Not a new best. Lesson L-17.
