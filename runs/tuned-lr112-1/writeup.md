# tuned-lr112-1: low-rank input projection, 2x112 r64 member (C2)

Parent: cons-level-1 (gru_innov 2x128, wmse plus level loss 0.5, seed 2, 6 epochs). Worktree base: ae2e444. Commit: 7ca740b.
Arm: tuned_specialist. Operator: mutation. Idea: a deployable seed-pair member (b-pair96 follow-up, brief
notes/retrieval/2026-10-28-brief.md, C2).

## What changed
- `src/models/gru_innov.py` adds an optional config key `proj_rank` (default None, so the parent is unchanged and no extra
  module or RNG draw happens). When it is set, `proj = nn.Linear(227, r, bias=False)` sits between the causal
  front-end and the first GRU layer. `StackedGRU` then takes r inputs. The batched forward and the ONNX
  StepWrapper both go through `project()`.
  - Init: orthogonal rows times gain sqrt(227/r), which preserves the norm in expectation like a JL projection. With this gain,
    GRU_0's pre-activation scale at init matches a dense GRU(227->H). The default Linear init would have shrunk it by
    about 3x in std.
- `src/fast_innov.py`: `read_core` finds the projection as the MatMul fed by `features`. It applies the event-cell remap
  (zero row for the non-group cell 22-44) to P's rows instead of W0's columns, and returns P as a 5th field. `build_graph`
  emits `MatMul(features, P) -> GRU_0 -> GRU_1 -> MatMul -> Add` (1 extra node). Dense models produce the same graph as before.
- `tests/test_gru_innov.py` now checks both the dense and the proj_rank variants. ONNX vs torch, row by row, over 2
  sequences: 1.8e-7 (dense) and 2.7e-7 (proj). The graph ops are `[MatMul, GRU, GRU, MatMul, Add]`. ALL OK.
- Config: the parent's config with `hidden: 112, proj_rank: 64`. Seed, epochs, level loss and internal val are unchanged.
- Parameters: P 227x64 = 14.5k and W0 3*112*64 = 21.5k, against a dense W0 of 3*112*227 = 76k. model.onnx is 0.60 MB (parent 0.95 MB).

## Probe
`probe` (64 seqs, 1 epoch) completed in 8 s. The first attempt hit a CUDA OOM because another process briefly took GPU 0
during cons-d6-1's tail. The rerun was clean.

## Training curve (internal val, 256 train seqs, same as the parent)
| epoch | loss | val_wp | cons-level-1 val_wp | diff |
|---|---|---|---|---|
| 1 | 2.1888 | 0.40392 | 0.41005 | -0.0061 |
| 2 | 2.0520 | 0.42147 | 0.42516 | -0.0037 |
| 3 | 2.0267 | 0.42754 | 0.43194 | -0.0044 |
| 4 | 2.0100 | 0.43119 | 0.43584 | -0.0046 |
| 5 | 1.9915 | 0.43272 | 0.43773 | -0.0050 |
| 6 | 1.9866 | 0.43342 | 0.43810 | **-0.0047** |

- Best epoch is 6 (kept). Training loss is the same objective as the parent's and is higher at every epoch (1.9866 vs 1.9702),
  so the member underfits rather than overfits.
- The internal-val penalty is -0.0047, three times the hypothesis bound of 0.0015 and about the same as the 2x96 member's
  search penalty (-0.0046 vs cons-ep6-1). Internal val is a weak proxy (L-15), so the search score decides. But
  this curve does not support the hypothesis: the 2x112 r64 member is not much closer to the parent than 2x96 was.

## Runtime
- Training: fit 478 s (about 74 s/epoch, against 48 s for the parent). The node was shared and the CPU was loaded:
  cons-d6-1 ran at about 71 s/epoch at the same time with the parent's architecture. So most of this is node load, not
  the model. Prediction took 8 s (search) and 13 s (vault).
- Self-check, infer image, search seq 0, determinism on, run back to back in ABAB order on the shared, loaded Xeon 6248R:

| run | parent cons-level-1 | tuned-lr112-1 |
|---|---|---|
| 1 | 75.1 us/row | 54.3 us/row |
| 2 | 73.7 us/row | 52.1 us/row |

  - The ratio is about 0.72. The absolute numbers are inflated by node load (the parent recorded 31.6 us/row when the node
    was quiet), so only the ratio is informative. On a quiet node the 0.72 ratio would give about 22-23 us/row for one member.
  - All runs were deterministic with no errors and a peak RSS of about 110 MB.
  - An earlier pair of self-checks that I accidentally ran concurrently (73.0 / 53.5) is overwritten and not used.

## Surprises
- The rank-64 bottleneck plus hidden 112 costs as much as dropping to 2x96. On this evidence the 227 inputs are not as
  redundant as hoped (I-18), or 6 epochs are too few for the factorised layer. The loss gap is still flat at epochs 4-6
  (-0.0046 to -0.0050), so more epochs are unlikely to close it at the same schedule.
