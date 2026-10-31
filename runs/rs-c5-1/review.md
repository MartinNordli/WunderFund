# Review: rs-c5-1 (idea c-5, SAM rho 0.05 on cons-ep6-1)

Reviewer verdict: **accept** (valid, clean negative result; the constraint flag is a node artefact). Lessons: L-18
(new), L-13, L-16, L-17, L-4.

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | `git diff 970f168 5670ca5 -- src/`: only src/train.py. `sam_perturb` saves w and adds rho*g/\|\|g\|\|, using the global L2 norm of the unclipped first gradient. Then zero_grad, a second forward/backward on the same batch, an exact copy-back of w, clip_grad_norm_(1.0) on the second gradient, and the AdamW and OneCycle steps. This is standard SAM (Foret et al.) as stated. config.json = the parent config + `sam_rho: 0.05` (seed 2, 6 epochs, lr 1e-3, bs 32). With `sam_rho` absent or 0 the path is the parent's. phi/c/inv_sigma are buffers (`register_buffer`), so they are not perturbed. |
| Base code | 970f168 (exp/speed-1) vs the parent's 6a73f0a. Training differs only by the NaN-target guard in loss_fn/score_internal (a no-op on train labels) and the `full_labels` branch, which is unused here (no `full_labels` key). The rest is the fast inference export. The worktree wt/rs-c5-1 is clean at HEAD 5670ca5 = record git_ref. |
| Mechanism active | train_meta logs `loss_sam` > `loss` at every epoch (gap 0.043 -> 0.017). fit_s 703 vs 320 for the parent. The probe on the same node gives 1.6x per step. |
| Leakage: future information | None new. The unidirectional GRU and causal AR(1) front-end are unchanged. SAM only changes the optimiser step. |
| Leakage: target / outside-train fit | None. AR(1) constants from 512 train seqs. Internal val (256 fold-0 train seqs) is used only for best-epoch selection, and best_epoch = 6 = final (annealed) anyway. |
| seq_ix / identity | Not used. |
| Label access | The diff and launch.log have no references to the sealed directory, eval/ (except the standard eval/run_solution.py self-check on search_X), data/splits/, search_y, vault_y or the vault mask. All commands ran through bin/launch with cwd wt/rs-c5-1. |
| Scorer | score.json from bin/score: parity_max_abs_diff 5.4e-6 (tol 2e-3), artifact 0.84 MB, peak 144 MB. submission/solution.py is byte-identical to cons-level-1 / cons-ema-1 (md5 0e77f85f...), the fast gru_innov path. model.onnx is 947,906 B, as in cons-level-1. The self-check gives deterministic=true. The parent cons-ep6-1 was exported with the older slow solution, so the graph is the same model but not the same file as the parent's. |
| Constraints | constraints_ok **false**: 73.6 us/row, projected 4059 s. **Node artefact**: timed on the shared Xeon 6248R. The same fast-path graph measures 30.7 us/row on the 8470 (cons-level-1). Not counted against the run. Re-time on the 8470 before any deployment (none planned). |
| GPU | Ran on GPU 0. GPU 1 fails CUDA context creation on this node (launch.log shows the gpu=1 attempts and then gpu=0). |

## Results (score.json vs cons-ep6-1)
- search 0.43634: **-0.0024 = -2.1 noise_std**, paired chain CI [-0.0044, -0.0005] (sd 0.0010), significant=false.
  t0 -0.0018, t1 -0.0030.
- masked 0.55639 (-0.0003), vault_mix 0.49273 (-0.0024). Per unit (0.125/0.241/0.469/0.657): -0.0022 / -0.0069 /
  -0.0045 / -0.0004.
- vs the current best xo-gm1-sig4-1 (0.43883): -0.0025. vs cons-level-1 (0.43978): -0.0034.
- Hypothesis (masked >= +0.002, all-rows not negative): **refuted** on both counts.
- Internal val trails the parent at every epoch (-0.0049 at epoch 1, then -0.0027 to -0.0032). The train loss at w is
  higher (1.3579 vs 1.3460 at epoch 6). Both curves still rise at epoch 6. Under the fixed 6-epoch OneCycle budget, SAM
  underfits. The small masked delta has no CI and is not a robustness gain (L-18).
- Kill: correct. Follow-ups (rho <= 0.01, SAM only in the anneal) have a low prior (L-18 rules).
