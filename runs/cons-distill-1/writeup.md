# cons-distill-1: distill the 3-seed ensemble into one gru_innov 2x128 student

Arm: conservative. Operator: mutation of cons-ep6-1 (seed 2, 6 epochs). idea_id: distill-ens3.
Code: commit d68a071 on exp/cons-distill-1. Its base is acdd9be (speed-1: fast export path). The model and training code are otherwise identical to 6a73f0a.

## What changed and why
ens-xo3-1 (the mean of xo-gm1-sig4-1 s2, rev-xo-s0 s0 and rev-xo-s1 s1) gains about +0.0036 on search but costs 140 us/row packed, so it cannot be deployed. This run trains one student of the same size and cost on a softened target.

- New `teacher` stage (`src/distill.py`, `python -m src.main teacher`):
  - It loads the three teacher checkpoints with their own configs.
  - It checks each teacher against its stored `preds/search.npy` on 64 search seqs. The max abs diff was 0.0 for all three.
  - It predicts all 9537 TRAIN seqs with the same batched causal fp32 path as the predict stage and averages the three in float32.
  - It writes `runs/cons-distill-1/teacher_train.npy` (float16, 763 MB, train_ids order).
- Training (`src/train.py`):
  - When `cfg.distill` is set, the loader reads a `TargetView` that returns `[y | teacher]` (4 channels).
  - `loss_fn` regresses on `0.5*clip(y) + 0.5*clip(teacher)` and keeps the wmse weights `|clip(true y)|`.
  - Internal validation (256 fold-0 seqs) still scores against the true y.
  - Everything else matches cons-ep6-1: same seed, so the same batch order; same AR(1) input constants fitted on 512 train seqs; 6 epochs of OneCycle.
- Export and inference are unchanged: lean ONNX core plus `solution_innov_fast.py`.
- Test: `tests/test_distill.py` checks that alpha=0 reproduces the plain wmse loss, that alpha=1 means a pure teacher target with true-y weights, and that TargetView indexing works.

Config: `"distill": {"teacher": "runs/cons-distill-1/teacher_train.npy", "alpha": 0.5, "teacher_runs": [...]}`.

## Caveat: in-sample teacher
The teachers were trained on these same train seqs, so the soft targets are in-sample.
- Teacher-mean wp on the 256 internal-val seqs (held out from all teachers): 0.4415.
- Teacher-mean wp on 256 in-sample train seqs: 0.4545.

So the teacher overfits only mildly, but its targets on the training rows are somewhat optimistic. The internal val seqs are the same for teachers and student (first 256 of fold 0) and were never trained on.

## Probe
A 64-seq, 1-epoch probe ran end to end in 7 s.

## Training curve (internal val wp, true labels)
| epoch | student (distill) | parent cons-ep6-1 | delta |
|---|---|---|---|
| 1 | 0.41395 | 0.40683 | +0.0071 |
| 2 | 0.42955 | 0.42341 | +0.0061 |
| 3 | 0.43365 | 0.42951 | +0.0041 |
| 4 | 0.43667 | 0.43439 | +0.0023 |
| 5 | 0.43741 | 0.43543 | +0.0020 |
| 6 | 0.43765 | 0.43598 | +0.0017 |

The best epoch was 6. The distillation gain is largest early in training and shrinks to about +0.0017 on internal val by the end. That is below the teacher's own val (0.4415), so the student captures roughly 30% of the teacher-vs-single gap on this val (0.0017 of 0.0055). The training loss is not comparable to the parent's because the target has lower variance.

## Runtime
- Teacher stage: 141 s. Fit: 345 s (epoch 1 took 76 s because of cold teacher reads, then 48 s per epoch). Predict search+vault: 35 s.
- Self-check in infer.sif (search seq 0, 1 thread): 30.9 us/row, deterministic=true, peak RSS 107 MB. The submission is 0.95 MB, the same size as the parent.
- Parity between row-by-row ONNX and the batched GPU preds on search seq 0: max abs diff 1.9e-5.

## Notes
- `teacher_train.npy` (763 MB) stays in the run dir because the config references it. It can be deleted after review, and `src.main teacher` regenerates it deterministically.
- The scores are for the orchestrator to produce. The kill criterion is paired search gain vs cons-ep6-1 < +0.002.
