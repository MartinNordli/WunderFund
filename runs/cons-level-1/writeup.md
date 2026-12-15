# cons-level-1: level-decoupled loss (idea d-3)

Parent: cons-ep6-1 (gru_innov 2x128, wmse, seed 2, 6 epochs). Worktree base: acdd9be (exp/speed-1, which has the fast
inference path). Commit: ae2e444. Arm: conservative. Operator: mutation.

## What changed and why
- `src/train.py`: `loss_fn(..., level_lambda)` adds `within_seq_loss` when `level_lambda` is nonzero. For each
  (sequence, target) the term computes w-weighted means over the supervised rows (w = mask(s >= 99) * |clip y| * finite):
  ybar of clipped y and fbar of pred. The term is
  `lambda * sum w ((y - ybar) - (pred - fbar))^2 / sum w`, and it uses the same denominator as wmse.
  Gradients flow through fbar. The rationale is in the brief: the population optimum stays the same, and the
  within-sequence (direction) component gets weight 1 + lambda against the per-sequence level component.
- Config: `"level_lambda": 0.5`. Everything else is identical to cons-ep6-1. The seed, the batch order and the
  epoch rule (best internal val epoch) are unchanged. The added term consumes no RNG.
- Training only. The export, ONNX graph and solution.py are the unchanged fast path from speed-1
  (`submission/solution.py` is byte-identical to `src/solution_innov_fast.py`).
- `tests/test_level_loss.py` passed. It checks that lambda = 0 equals plain wmse, matches a brute-force per-sequence
  reference, checks invariance to a per-(sequence, target) constant shift of pred, gives zero when pred = y + const,
  and checks that gradients are finite.

## Probe
I ran no separate probe. The change is a single loss hook, which the unit test covers. Epoch 1 of the full run
served as the smoke check.

## Training curve (internal val, 256 fold-0 train seqs; same-seed parent in brackets)
| epoch | loss (wmse + 0.5 within) | val_wp | parent val_wp |
|---|---|---|---|
| 1 | 2.1734 | 0.41005 | 0.40683 |
| 2 | 2.0420 | 0.42516 | 0.42341 |
| 3 | 2.0165 | 0.43194 | 0.42951 |
| 4 | 1.9981 | 0.43584 | 0.43439 |
| 5 | 1.9773 | 0.43773 | 0.43543 |
| 6 | 1.9702 | 0.43810 | 0.43598 |

Best epoch 6 (kept). Internal val is above the parent at every epoch (+0.0021 at epoch 6). Internal val is noisy
and is not the selection criterion (L-15), so the search and masked scores from the orchestrator decide.
The loss values cannot be compared with the parent's, because they include the extra term.

## Runtime
- Training: 317 s for fit (about 48 s/epoch, the same as the parent). Predicting search and vault took 17 s.
- Inference selfcheck (infer image, search split, 1 seq, determinism on): 31.6 us/row, deterministic, no
  errors, peak RSS 107 MB. This is within the about 49 us/row local budget (L-14 correction).
- Artifact: model.onnx 0.95 MB + input_constants.json + solution.py.

## Surprises / notes
- None. The extra term adds no measurable training time.
- Search preds have shape (1070, 20000, 2), the same as the parent.
