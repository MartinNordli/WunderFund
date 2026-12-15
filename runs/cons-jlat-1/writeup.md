# cons-jlat-1: train-only joint tick-lattice auxiliary (idea d-1)

Parent: cons-ep6-1 (gru_innov 2x128, wmse, seed 2, 6 epochs). Branch exp/cons-jlat-1 from acdd9be (exp/speed-1), commit
e6f743a. Arm: conservative, operator: mutation.

## What changed and why
- The idea: the joint cell (k0, k1) in the coarse-tick groups carries spread-state/direction coupling (the parity of
  k0+k1) that per-target marginals cannot (L-3 tested only marginals and swapped the head). Here the wmse head stays the
  only output, and an auxiliary head shapes the trunk.
- `src/models/jlat.py` (new):
  - `unit_groups(y, warmup)` mirrors eval/run_eval.py `seq_units`: the mean |t/u - round(t/u)| over the nonzero
    targets of rows >= 99, using train labels only, computed per batch on the GPU.
  - `JointLatticeAux` is one Linear(128 -> 130) on the layer-2 GRU states, sliced into two separate softmaxes:
    - 0.46854 group: |k| <= 4, 81 cells;
    - 0.65687 group: |k| <= 3, 49 cells.
  - Cell = (round(clip(y0)/u), round(clip(y1)/u)), clamped to |k| <= K.
  - CE is weighted per row by (|clip y0| + |clip y1|)/2 on rows s >= 99 with finite targets. It is a weighted mean over
    the aux rows of the batch and is 0 in a batch without coarse-group sequences.
- `src/models/gru_innov.py`:
  - The aux head is built only when `jlat_lambda > 0`, after the trunk, so the trunk init is the parent's.
  - `forward(..., return_hidden=True)` also returns the layer-2 states. `src/models/gru.py` StackedGRU got the same
    flag; the default path is unchanged.
- `src/train.py`:
  - loss = wmse + 0.3 * CE.
  - Each epoch logs the wmse part, the aux CE, the group counts and the worst unit residual.
  - Internal val is also reported per unit group, computed from the same predictions, so the overall val_wp formula
    is unchanged.
- Config: the parent's plus `"jlat_lambda": 0.3`. Seed, schedule, data order and epoch rule are the same as the parent's.
- Export:
  - The aux head is not exported, since StepWrapper uses `model.gru` only.
  - submission/solution.py is byte-identical to the speed-1 fast path (cmp against cons-ema-1).
  - input_constants.json is identical, and model.onnx has the same size (947,906 bytes).

## Probe
- 64 seqs, 1 epoch: runs end to end, aux CE 4.0 at the start, max unit residual 1.8e-4.

## Training curve (internal val, 256 train seqs of fold 0; n per unit 25/32/82/117)
| epoch | wmse | aux CE | val_wp | parent val_wp | 0.125 | 0.241 | 0.469 | 0.657 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.5055 | 2.467 | 0.40554 | 0.40683 | 0.5661 | 0.4897 | 0.3519 | 0.2612 |
| 2 | 1.3990 | 2.000 | 0.42260 | 0.42341 | 0.5761 | 0.4980 | 0.3810 | 0.2802 |
| 3 | 1.3790 | 1.966 | 0.42916 | 0.42951 | 0.5803 | 0.5096 | 0.3904 | 0.2852 |
| 4 | 1.3657 | 1.955 | 0.43243 | 0.43439 | 0.5829 | 0.5102 | 0.3970 | 0.2896 |
| 5 | 1.3522 | 1.948 | 0.43383 | 0.43543 | 0.5852 | 0.5111 | 0.3986 | 0.2911 |
| 6 | 1.3483 | 1.947 | 0.43463 | 0.43598 | 0.5858 | 0.5121 | 0.3988 | 0.2919 |

- The best epoch is 6, the annealed final checkpoint, as in the parent.
- The aux CE plateaus at about 1.95 nats from epoch 3 on. The trunk learns little more about the joint cell after
  the high-LR phase.
- Every epoch's wmse part (1.3483 at epoch 6) is within 0.003 of the parent's total wmse loss (1.3460). So the aux
  head barely moved the main loss, but its signal did not help either.

### Paired per-unit internal val vs the parent (same 256 seqs; logs/val_by_unit.json, script logs/val_by_unit.py)
| | all | 0.12543 | 0.24133 | 0.46854 | 0.65687 |
|---|---|---|---|---|---|
| cons-ep6-1 | 0.43598 | 0.58816 | 0.51529 | 0.39837 | 0.29470 |
| cons-jlat-1 | 0.43463 | 0.58576 | 0.51208 | 0.39878 | 0.29187 |
| delta | -0.0014 | -0.0024 | -0.0032 | +0.0004 | -0.0028 |

- The parent checkpoint reproduces its logged val_wp exactly (0.43598).
- Internal val is noisy: the seq-bootstrap sd of a same-seed paired diff is about 0.001 overall (L-15), and more
  per group.
- Even so, the targeted 0.657 group is lower on internal val (-0.0028), not higher. So internal val gives no support
  for the hypothesis's +0.005. The orchestrator's search score decides.

## Runtime
- Train: fit_s 327 s (parent 320 s); epochs take 49-50 s each. The aux head costs about 1%.
- Inference: self-check on search (1 seq, warm) gives 30.97 us/row with deterministic=true. This is the same fast
  path and the same graph as the speed-1 siblings.
- Artifact: about 0.96 MB unzipped.

## Surprises and notes
- Unit identification from train labels is clean: the worst best-fit residual over all train sequences is 3.8e-4,
  against about 0.25 for a wrong unit.
- Per epoch the batches contained 3006 sequences of the 0.469 group and 3985 of the 0.657 group.
- The joint-cell CE stops improving early (from epoch 3). With lambda 0.3 it acts mostly as a constant-gradient
  regulariser on the late trunk.
