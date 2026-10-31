# Review: xo-lvwd-1-rs (verification: seed rerun of xo-lvwd-1, seed 1)

Reviewer verdict: **accept_with_caveat** (valid verification run; the constraint flag is a node artefact). Lesson: L-17.
I launched this run (reviewer verification, strategy_arm "verification"). The code is the reviewed exp/xo-lvwd-1
430bc1c, so this is not a review of my own code.

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | config.json = runs/xo-lvwd-1/config.json with only seed 2 -> 1 (level_lambda 1.0, weight_drop 0.25, locked_drop 0.1, 8 epochs). launch.log: `env -C wt/xo-lvwd-1` (clean worktree, HEAD 430bc1c = record git_ref). |
| Mechanisms active | Training loss 2.88 -> 2.60 (level term on; wmse alone is ~1.3-1.5). The cuDNN non-contiguous-weights warning from the `_VF.gru` DropConnect path appears in stdout.log, so the weight-drop path ran. Final-epoch loss 2.598 vs 2.549 for the no-dropout ablation, consistent with active dropout. |
| Leakage: future / target / outside-train fit | None. Same code as xo-lvwd-1 (audited there). AR(1) constants come from 512 train seqs (`input_constants` log line). Internal val (256 fold-0 train seqs) is used only for best-epoch selection. |
| seq_ix / identity | Not used. |
| Label access | No new code. Logs reference only data/dev memmaps and the run dir. |
| Scorer | score.json present: parity_max_abs_diff 1.1e-5 (tol 2e-3), deterministic true, errors [], artifact 0.84 MB, peak 142 MB. submission/solution.py is byte-identical to src/solution_innov_fast.py at 430bc1c. model.onnx has the same size (947,906 B) as xo-lvwd-1's. |
| Constraints | constraints_ok **false**: 73.6 us/row, projected 4057 s (sec_per_seq 1.47 vs 0.61 for xo-lvwd-2). **Node artefact**: it was timed on a shared Xeon 6248R (load ~21), not the Xeon 8470 the PLATFORM_FACTOR is calibrated on. The inference graph is the same as xo-lvwd-1's (30.8 us/row, ok). Not counted against the recipe. Re-time on the 8470 before deploying it as an ensemble member. |

## Results
- search 0.43768 (t0 0.43348, t1 0.44187), masked 0.5579, best epoch 6 (internal val 0.4352; it falls slightly at
  epochs 7-8).
- vs the same-seed 8-epoch base rev-xo-s1 (0.43781, masked 0.5583, best epoch 6, val 0.4375): **-0.0001 / masked
  -0.0004**, no paired CI computed. Per unit (0.125/0.241/0.469/0.657): -0.0009 / +0.0074 / +0.0010 / -0.0040.
- vs xo-lvwd-1 (s2, the scorer's parent): -0.0022, CI [-0.0040, -0.0004], gain_norm -1.9. This is a seed draw, not a
  technique effect. A cross-seed paired CI can exclude zero (L-4, L-9).
- Reading: the base already stopped at epoch 6, the highest internal val of any base, so there was no early mid-LR
  checkpoint for the recipe to fix. The recipe also stopped at epoch 6 and gained nothing. The 3-seed recipe vs
  same-seed 8-epoch base is +0.0010 / +0.0053 / -0.0001 (mean +0.0021 = 1.8 noise_std, n.s.). The gain orders by how
  early the base stopped (L-17).
- Not a new best: 0.43768 < xo-gm1-sig4-1 0.43883.
