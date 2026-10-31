# cons-d7-1: Rao-Blackwellised targets from a cross-fitted hindsight teacher (idea d-7)

Parent: cons-level-1 (gru_innov 2x128, wmse + level loss 0.5, seed 2, 6 epochs; git ae2e444). Commit: 12ec047.
Arm: conservative. Operator: mutation. Inference graph unchanged: `submission/solution.py` is byte-identical to the
parent's, and `model.onnx` has the same architecture and size (0.95 MB).

## What changed
- `src/models/gru_innov.py`: `n_out` (default 2) so the teacher can have 4 outputs.
- `src/train.py`, `loss_fn`:
  - `delay` (teacher): the target at row s is y[s-h], and the supervised rows are s >= 99+h.
  - kind `teacher`: wmse on the T head (outputs 0-1) plus unweighted MSE of the D head (outputs 2-3) on |clip y|.
  - kind `soft` (student): the targets file supplies [T0, T1, D0, D1]. Loss = sum D (pred - T)^2 / sum D, plus the
    same level term (lambda 0.5) with D as the weight.
  - `fit(y_fit=..., epoch_cb=...)`, and `final_ckpt` keeps the annealed epoch-6 weights (L-17). Internal val is
    still logged.
- `src/distill.py` (new), `python -m src.distill teacher --half k`:
  - Trains teacher k on the train seqs of folds `train_folds[k]`, minus internal val. Halves are [1,2] (3815 seqs)
    and [0,3,4] (5466 seqs).
  - The folds are split_v2 chain groups, and the code asserts that a teacher's training and held-out sets share
    no chain.
  - The teacher predicts every other train seq. Its output read at row r+200 is written into one targets memmap,
    `cache/cons-d7-1/targets.npy` (float32 (9537, 20000, 4), 3.05 GB, regenerable).
  - The file starts as the raw recipe (T = clip y, D = |clip y|). Rows > 19799, warm-up rows and NaN-label rows keep
    the raw values.
  - Every student training seq gets its target from exactly one teacher that never saw that seq or its chain (L-15).
  - Teachers use the parent recipe (6 epochs, level 0.5, final checkpoint, no val selection), with seeds 102 and 202.
- `src/main.py`: when `cfg.distill` is set, `fit` trains on the targets file. It refuses to run unless both halves
  are done.
- `tests/test_distill.py` passes. It checks:
  - the delayed teacher loss equals wmse on the shifted labels plus the D-head MSE, with no gradient before row 99+h;
  - the soft loss with raw-recipe targets equals wmse, for lambda 0 and 0.5;
  - the read-out alignment.

## Probe
- 64-seq, 1-epoch teacher and student probes ran end to end.
- The targets file was replaced only on held-out seqs and only on rows 99..19799. The tail rows matched the raw
  labels.
- The parent WP recomputed on the gate rows (0.4382) matches its logged internal val (0.4381).

## Stage 0 (teacher gate): PASS
The gate rows are internal val: 256 fold-0 train seqs, held out from teacher 0 and chain-disjoint from it. Rows
99..19799, all rows, weighted Pearson (eval/metric.py formula), mean over t0/t1. Files are in `stage0/` (gate.json,
teacher0_meta.json).

| epoch | teacher-0 WP (read at r+200) | causal parent WP | gain | corr(D^, abs y) |
|---|---|---|---|---|
| 1 | 0.7684 | 0.4382 | +0.330 | 0.44 |
| 2 | 0.8213 | 0.4382 | +0.383 | 0.57 |
| 4 | 0.8429 | 0.4382 | +0.405 | 0.65 |
| 6 | 0.8464 | 0.4382 | **+0.408** (threshold +0.05) | 0.66 |

- The label-weighted MSE against the teacher is 0.493, against the parent 1.405.
- Teacher 1 reaches 0.862 on the same rows. That number is not clean: val shares chains with teacher 1's fold-0
  training seqs.
- Cross-fitted targets on 400 sampled student-training seqs (`stage0/targets_diag.json`):
  - WP(T^, y) is 0.840 / 0.829.
  - The |y|-weighted residual variance of y - T^ is 30% / 31% of the label's.
  - corr(D^, |y|) is 0.66 and mean D^ is 0.69 (mean |y| is 0.70).
  - D^ < 0.05 on only about 1% of rows.

## Stage 1: student (seed 2, 6 epochs, soft targets, level 0.5, final checkpoint)
Internal val (256 fold-0 seqs, raw labels; the same-seed parent cons-level-1 is in brackets):

| epoch | loss (soft + 0.5 within) | val_wp | parent val_wp |
|---|---|---|---|
| 1 | 1.4287 | 0.3708 | 0.4100 |
| 2 | 1.3349 | 0.3869 | 0.4252 |
| 3 | 1.3223 | 0.3842 | 0.4319 |
| 4 | 1.3148 | 0.3884 | 0.4358 |
| 5 | 1.3053 | 0.3906 | 0.4377 |
| 6 | 1.3042 | **0.3914** | 0.4381 |

The student is about 0.047 below the parent at the final checkpoint on internal val, with a deficit at every epoch.
Internal val is not the selection criterion, so the orchestrator's search and masked scores decide. A deficit this
large is far outside the internal-val noise seen before (sd about 0.001, L-15).

### Why: the teacher is biased in the causal component (`stage0/why_diag.json`; internal val, teacher 0 held out)
| | t0 | t1 |
|---|---|---|
| WP(y, student) / WP(y, parent) | 0.404 / 0.449 | 0.380 / 0.427 |
| WP(T^, student) / WP(T^, parent), abs-y weights | 0.482 / 0.462 | 0.473 / 0.453 |
| WP(T^, student) / WP(T^, parent), D^ weights | 0.486 / 0.421 | 0.486 / 0.423 |
| WP(y - T^, parent): parent predicts what the teacher misses | **0.119** | **0.088** |
| WP(y - T^, student) | 0.002 | -0.030 |

- The student learned its target well: it tracks T^ better than the parent does.
- But T^ is not the conditional mean the tower-property argument needs. The label residual the teacher leaves,
  y - T^, is predictable from causal features, and the parent captures that part (WP 0.09-0.12).
- With 200 rows of hindsight the teacher's loss is dominated by the observable future move (R^2 about 0.7). Its fit
  of the small causal component is weaker than what a causal model gets from raw labels, and it was trained on only
  40-57% of train.
- The student inherits that bias and cannot correct it, because it never sees y.
- So the variance cut does not come for free. Teacher estimation error that is correlated with x_{<=r} sets a
  ceiling on the student, and here that ceiling is well below the parent.
- The raw residual noise the idea wanted to remove is mostly the future-move component, which the parent already
  averages over about 185M rows (L-15).

## Runtime
- Training, 1121 s total:
  - teacher 0: 388 s fit + 47 s write; teacher 1: 256 s + 33 s;
  - student: 397 s, about 59 s/epoch (the parent took 48 s/epoch: the soft targets memmap is a second 3 GB read
    stream);
  - prediction: 34 s for search and vault.
- First-epoch I/O was cold for the teacher-0 folds (175 s).
- Selfcheck (infer image, search, 1 seq, determinism): 75.5 us/row, deterministic, no errors, peak RSS 110 MB.
  - On this node at the same moment the parent's identical graph measured 73.8 us/row
    (`logs/selfcheck_parent_same_node.json`). The node is slow (the brief warns of about 2.4x).
  - The inference graph is unchanged, so platform timing inherits the parent's (30.7 us/row on the scorer node).
- Artifact: model.onnx 0.95 MB + input_constants.json + solution.py.

## Surprises / notes
- The hindsight teacher is far stronger than expected (WP 0.85). The label is mostly observable from the next 200
  rows of features. So the target noise drops by about 30% of the label variance, not "several times".
- Despite the clean cross-fitting (chain-disjoint halves, asserted), the student loses about 0.047 on internal val.
  The mechanism is teacher bias in the causal component, not leakage or label copying.
- A version of this idea would need the teacher's causal component to be at least as good as a causal model's. One
  option: T^ = parent prediction + teacher-estimated residual, with the teacher trained on y minus the cross-fitted
  causal prediction. That is a different idea and was not run.
- Cleanup: `cache/cons-d7-1/targets.npy` (3.05 GB) and `ckpt/teacher{0,1}.pt` can be deleted after review.
