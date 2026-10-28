# Review: cons-ep6-1 (seed 2) with seed replicate cons-ep6-2 (seed 0)

Reviewer, 2026-10-28. Idea L-9-early-peak: OneCycle schedule shortened from 8 to 6 epochs on the wmse + innovation
2x128 GRU (gru_innov). Parents: xo-gm1-sig4-1 (seed 2, the current best) and rev-xo-s0 (seed 0).

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | Pass. The config diff against each same-seed parent is only `"epochs": 8 -> 6` (diff runs/xo-gm1-sig4-1/config.json vs runs/cons-ep6-1/config.json, and runs/rev-xo-s0/config.json vs runs/cons-ep6-2/config.json). The code is the parent's own git_ref 6a73f0a, so the src/ diff is empty. launch.log shows `env -C wt/xo-gm1-sig4-1 python -m src.main all`. That worktree is clean at HEAD 6a73f0a, as for rev-xo-s*. |
| Same-seed pairing | Pass. At seed 2, epoch 1-3 val (0.40683 / 0.42341 / 0.42951) tracks the 8-epoch run (0.40690 / 0.42298 / 0.42919). The small drift comes from the shorter OneCycle LR curve, not from a different batch order. |
| Future-information leakage | None new. The model, front-end and causal unidirectional GRU are unchanged from the audited parent (runs/xo-gm1-sig4-1/review.md). |
| Target info / fitting outside train | None new. Input constants are fitted on 512 train seqs (`n_seqs: 512`, as in the parent). Best-epoch selection uses the 256 internal-val train seqs. No search or vault rows are used for fitting. |
| seq_ix as feature | No (unchanged code). |
| Label access | Clean. There is no src/ change, and a grep of the stdout logs and submission/solution.py for secure/eval/splits/search_y/vault_y finds nothing. |
| Scorer and constraints | Pass. score.json exists for both runs, with constraints_ok=true and timing after the 997aa76 fix: 45.6 / 47.4 us/row, runtime_s 1796 / 1869 (< 2700), artifact 0.84 MB. Parity max abs diff is 1.2e-5 / 8.8e-6 (< 2e-3), and row-by-row self-check deterministic=true. submission/solution.py is byte-identical to each parent's, and only the ONNX weights differ. |
| Significance | cons-ep6-1 vs xo-gm1-sig4-1: -0.0001 (gain_norm -0.08), CI [-0.0015, +0.0013], not significant. cons-ep6-2 vs rev-xo-s0: +0.0035 (gain_norm 3.1), CI [+0.0013, +0.0062], significant. |

## Results (scorer numbers; internal val from train_meta.json)
| Seed | 8 ep search (best ep) | 6 ep search (best ep) | Delta search | Delta masked | Internal val at best epoch 8 ep -> 6 ep |
|---|---|---|---|---|---|
| 2 | 0.43883 (ep 5) | 0.43874 (ep 6) | -0.0001 | +0.0000 | 0.43575 -> 0.43598 (+0.0002) |
| 0 | 0.43373 (ep 5) | 0.43725 (ep 6) | +0.0035 | +0.0006 | 0.43503 -> 0.43508 (+0.0000) |

Per-unit deltas (0.125 / 0.241 / 0.469 / 0.657):
- seed 2: -0.0012 / +0.0003 / +0.0004 / -0.0018;
- seed 0: -0.0025 / +0.0001 / +0.0060 / +0.0033.

The signs are mixed across seeds, with no consistent group pattern.

## Judgement
- **Equal within noise.** The 2-seed mean gain is +0.0017. The two values differ by 0.0036, and the seed sd of a 2-model gain on this trunk is 0.0033 (L-9), so the SE of the mean is about 0.0023. The seed-0 bootstrap CI excludes 0, but it covers only search-sampling noise, not seed noise (L-9). Internal val, which ranked seeds the same way as search in L-9, shows +0.0002 / +0.0000, so it does not echo the seed-0 search gain. The hypothesis (+0.002..+0.005 at each seed) is not confirmed. Seed 2 refutes its strong form.
- **Seed spread: not shown to shrink.** On search, the |s2 - s0| gap is 0.0015 at 6 epochs vs 0.0051 at 8 epochs. On internal val the gap is 0.0009 vs 0.0007. Two points per arm cannot estimate a spread. The search gap closes because seed 0 rose, and internal val does not show that rise.
- **What 6 epochs does buy:**
  - The val curve rises to the last epoch at both seeds (ep 5 -> 6: +0.0005 / +0.0007). The deployed checkpoint is therefore the annealed final one, not an early-stopping pick at mid-LR (ep 5 of 8). That removes the reliance on the noisy 256-seq best-epoch selection.
  - fit_s falls 415 -> 320 s (-23%). Inference is unchanged (same graph and solution.py).
- **Protocol rule "within noise, prefer the faster one" applies.** Make 6 epochs the default schedule for gru_innov children and for seed or snapshot ensemble members. Do not relabel the current best on this evidence. xo-gm1-sig4-1 (0.43883) and cons-ep6-1 (0.43874) are the same model at seed 2 within 0.0001, and either can serve as the node. cons-ep6-1 is the faster recipe.

## Verdict
- cons-ep6-1: **accept_with_caveat**. Valid and clean. Equal to the parent within noise at about 77% of the training time. The +0.0017 2-seed mean is not a measured gain.
- cons-ep6-2: **accept_with_caveat** (verification). Its significant +0.0035 is a single-seed draw that internal val does not echo, so it is not a new best.
- Lessons: L-13 (new), L-9 (caveat updated), L-4.
