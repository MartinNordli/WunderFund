# Review: xo-lvwd-1 (seed 2) and xo-lvwd-2 (seed 0), crossover d-3 + adj-5

Reviewer verdict: **accept_with_caveat** for both. Lesson: L-17 (cites L-4, L-9, L-13, I-22).
Code: exp/xo-lvwd-1 430bc1c = merge of ae2e444 (cons-level-1, d-3) and c146ef7 (cons-wdrop-1, adj-5). Both branch from
acdd9be (exp/speed-1). Run from wt/xo-lvwd-1 (clean, HEAD 430bc1c). Config: gru_innov 2x128, wmse, 8 epochs, OneCycle,
best internal-val epoch, level_lambda 1.0, weight_drop 0.25, locked_drop 0.1.

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | Yes. `git diff acdd9be 430bc1c -- src/` contains exactly (a) `within_seq_loss` in train.py (d-3: lambda x w-weighted squared error after removing each (sequence, target) w-mean from y and pred, same denominator as wmse) and (b) recurrent DropConnect on weight_hh via `torch._VF.gru` + locked (B,1,H) inter-layer dropout in gru.py, with config passthrough in gru_innov.py (adj-5). Configs set the three keys; everything else equals xo-gm1-sig4-1 / rev-xo-s0. |
| Merge correctness | Clean union with disjoint files: merge vs c146ef7 differs only in train.py + tests/test_level_loss.py; merge vs ae2e444 only in models/gru.py + gru_innov.py. Each side's diff vs the base is byte-identical to its contribution, with no conflict edits. |
| Mechanisms active in training | level: `loss_fn(..., cfg.get("level_lambda"))` in the fit loop. Training loss is 2.61-2.88 vs about 1.33-1.52 for wmse alone, so the extra term is on. DropConnect/locked: gated on `self.training`; the cuDNN "weights not contiguous" warning from `_VF.gru` (gru.py:22) appears in both stdout logs, so the weight-drop path ran. The best epoch moved 5 -> 7 / 8, as in cons-wdrop-1. |
| Off at inference | predict() calls `model.eval()`; export uses `model.cpu().eval()`. In eval, GRUBlock returns plain `self.gru(x, h)` and locked dropout is skipped. The level term is loss-only. submission/solution.py is byte-identical to src/solution_innov_fast.py (unchanged fast path). |
| Leakage: future info | None added. The per-sequence means in `within_seq_loss` are over the whole sequence, but only inside the training loss on training labels. Predictions remain causal (unidirectional GRU, same front-end). |
| Leakage: target in features / fit outside train | None. AR(1) constants: 512 train seqs (`input_constants` log line), unchanged code. Internal val (256 fold-0 train seqs) is used only for best-epoch selection, as in all parents. |
| seq_ix / identity | Not used. |
| Label access | Diff scan for secure/eval/splits/search_y/vault_y/sealed: no matches. Logs show only data/dev memmaps. |
| Scorer + constraints | score.json present for both: constraints_ok true, parity 1.6e-5 / 8.2e-6 (tol 2e-3), 30.8 / 30.5 us/row (projected 1697 / 1685 s), artifact 0.84 MB, deterministic, no errors. The parity check compares eval-mode GPU preds to the row-by-row ONNX path, so it also confirms that no dropout leaks into prediction. |
| Determinism | Selfcheck `deterministic: true`. Inference path unchanged from speed-1. |

Minor: `_VF.gru` re-compacts weights every call (cuDNN warning). Training time is unchanged (fit 419 s vs 415 s), so it costs nothing.

## Results (scorer numbers; deltas are differences of score.json values unless a CI is given)
| | seed 2 | seed 0 |
|---|---|---|
| crossover search | 0.43986 | 0.43894 |
| vs 8-ep base (xo-gm1-sig4-1 / rev-xo-s0) | +0.0010, CI [-0.0014, +0.0036] n.s. | +0.0053, CI [+0.0019, +0.0093] sig. |
| vs 6-ep base (cons-ep6-1 / cons-ep6-2), the L-13 default | +0.0011 | +0.0017 |
| masked vs 8-ep base | +0.0030 | +0.0026 |
| masked vs 6-ep base | +0.0030 | +0.0020 |
| internal val best vs 8-ep base | +0.0020 (0.4378 vs 0.4358) | -0.0002 (0.4348 vs 0.4350) |
| best epoch (8-ep base) | 7 (5) | 8 (5) |
| per unit vs 6-ep base (0.125/0.241/0.469/0.657) | +0.0050/+0.0029/+0.0014/-0.0002 | +0.0031/+0.0046/+0.0024/+0.0010 |

Components at seed 2: level lambda 1.0 (cons-level-3, 6 ep) +0.0006 search / +0.0021 masked vs cons-ep6-1; wdrop (cons-wdrop-1,
8 ep) +0.0004 / +0.0018 vs xo-gm1-sig4-1. Sum +0.0010 / +0.0039; the crossover gives +0.0010 / +0.0030. All-rows adds up
exactly, masked is about 0.001 sub-additive (within noise). The crossover is not separable from either single component
(vs cons-level-3 +0.0005 [-0.0010, +0.0021], vs cons-wdrop-1 +0.0007 [-0.0016, +0.0029]).

## Reading
- The significant seed-0 result is mostly not the regularisers. rev-xo-s0 is a weak draw of the 8-epoch rule, which
  picks the mid-LR epoch-5 checkpoint. Shortening the schedule alone (cons-ep6-2, annealed final checkpoint)
  recovers +0.0035 of the +0.0053. The regularisers' share is about +0.0017 (no CI; same-seed schedule pairs have paired sd
  0.0007-0.0013, L-13). The regularisers make 8 epochs choose a late, near-annealed checkpoint (epochs 7/8), as 6
  epochs does. So "s0 no longer weak" is mostly the L-13 effect.
- Seed spread: |s2 - s0| on search is 0.0051 (8-ep base), 0.0015 (6-ep base) and 0.0009 (crossover). On internal val it is
  0.0008, 0.0009 and 0.0030. Two seeds per arm, and the two proxies disagree, so variance reduction is not shown.
  The seed-1 rerun (xo-lvwd-1-rs) adds the third point.
- The real effect vs the current default recipe (6 epochs) is about +0.0014 all-rows (1.2 noise_std, 2 seeds) and
  +0.0025 masked. The masked/all ratio is > 1, and the gain sits in the small-unit groups (0.125/0.241), which is the
  level-loss signature (cons-level-3: +0.0057/+0.0041/+0.0016/-0.0019) and the row type the vault/LB mask weights up (I-22).
- Expected LB (I-22: use the masked gain): about +0.002 to +0.003 over the same recipe without regularisers. That is
  below the ~0.005 readable LB delta. For train-only weights the LB is about 0.647 + 0.0025 = 0.650; for a full-data
  retrain about 0.651 + 0.0025 = 0.654. Both are below the 0.66 submission threshold, so do not submit it alone.
- By protocol: xo-lvwd-1 has the highest search (0.43986) but is not significant vs the current best. xo-lvwd-2 is
  significant vs its own parent, but its search (0.43894) equals the current best. The recipe is a free (0 us/row,
  0% train time) small improvement and a reasonable new default for members, pending the seed-1 rerun and the ablation.

## Verification (launched by the reviewer from wt/xo-lvwd-1, 430bc1c)
- xo-lvwd-1-rs: seed 1, full recipe, GPU 0. Compare with rev-xo-s1 (0.43781, 8 ep, best epoch 6).
- xo-lvwd-2-abl: seed 0, level lambda 1.0 only (weight_drop 0, locked_drop 0), 8 epochs, GPU 1. vs xo-lvwd-2 it isolates
  the dropout component at s0. vs rev-xo-s0 it isolates the level loss at 8 ep and tests whether the level loss alone
  also escapes the epoch-5 checkpoint.
- Both need scoring by the orchestrator. Useful extra paired CIs: xo-lvwd-2 vs cons-ep6-2, and xo-lvwd-1-rs vs rev-xo-s1.

## Verification result (2026-10-31; scorer numbers, deltas are score.json differences unless a CI is given)
| run | search | masked | best epoch | int. val | vs same-seed 8-ep base | vs xo-lvwd parent |
|---|---|---|---|---|---|---|
| xo-lvwd-1-rs (s1, full recipe) | 0.43768 | 0.5579 | 6 | 0.4352 | rev-xo-s1 (0.43781, ep 6, val 0.4375): -0.0001 / masked -0.0004 | vs xo-lvwd-1 (s2, different seed): -0.0022 [-0.0040, -0.0004] |
| xo-lvwd-2-abl (s0, level only) | 0.43336 | 0.5557 | 6 | 0.4342 | rev-xo-s0 (0.43373, ep 5): -0.0004 / masked -0.0001 | vs xo-lvwd-2: -0.0056 [-0.0094, -0.0022] |

- The seed rerun does not replicate the gain. Over 3 seeds the recipe is +0.0010 / +0.0053 / -0.0001 vs the same-seed
  8-epoch bases: mean +0.0021 (1.8 noise_std), seed sd 0.0029, not significant. Masked: +0.0030 / +0.0026 / -0.0004.
  At s1 the base already stopped at epoch 6 with the best internal val of any base. The recipe also stopped at epoch 6
  there and gained nothing. So the gain tracks how early the base stopped (L-17).
- The ablation shows that the s0 gain needs the dropout, and the dropout's role there is the late checkpoint. The level
  loss alone at 8 epochs picks epoch 6 and gives nothing over rev-xo-s0. Adding the dropout moves the pick to epoch 8
  (annealed) and gives +0.0056. That gain sits in the large units (0.469/0.657), the units cons-ep6-2's shorter
  schedule lifts at s0. The level loss's own signal comes from the 6-epoch runs: cons-level-1/-2/-3 are +0.0011 /
  +0.0005 / +0.0006 (masked +0.0014 / +0.0009 / +0.0021).
- The recipe's seed sd is 0.0011 (search) vs 0.0027 for the 8-epoch bases. Internal val does not narrow, and the
  narrowing is mostly the weak s0 base fixed. This is not shown to be variance reduction.
- Constraints: both verification runs report constraints_ok false (73.6 / 74.4 us/row, projected 4057 / 4104 s). They
  were timed on a shared Xeon 6248R (load ~21), not the calibrated Xeon 8470. The graph is the same as this run's
  (30.8 us/row, ok): same model.onnx size, byte-identical solution.py. This is a node artefact and does not count against
  the recipe.
- Verdict update: this run stays accept_with_caveat. It is not a new best: 0.43986 vs xo-gm1-sig4-1 0.43883, +0.0010
  = 0.9 noise_std, CI [-0.0014, +0.0036]. The 3-seed recipe mean is 0.43883, identical to the current best. The
  recommended default stays 6 epochs (L-13) and adds the level loss. The 8-epoch dropout stack is not the default
  (L-17).
