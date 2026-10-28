# full-xo-1: full-data training (train + search + valid labels), LB probe

Parent: xo-gm1-sig4-1 (gru_innov, 2x128 GRU, sig-4 innovation inputs + event bits, wmse loss).
Config: the parent config with epochs 6 (L-13), seed 2, and `"full_labels": ["search", "vault"]`.
Code: wt/full-xo-1, commit b89d226 (branch exp/full-xo-1, parent commit 6a73f0a).

**Provenance:** this model is trained on search and valid (vault) labels. Its search and vault scores are
in-sample, so it must never be used for selection or vault comparison. It is only a public-LB probe of
whether data from the valid period helps.

## What changed
- `src/data.py`: `ConcatSeqs` is a read-only view that concatenates the memmaps on axis 0 without copying
  them. It uses global sequence indices and supports `v[int]`, `v[int_array]` and `v[int_array, slice]`
  (each part is read with its local indices sorted, so the reads BatchLoader makes stay sorted).
  `split_of` and `split_counts` report which split each index belongs to. `full_train_view(full_labels)`
  builds X = [train_X | search_X | vault_X] and y = [train_y | $WF_LABELS/search_y.npy | $WF_LABELS/vault_y.npy],
  with the label files memory-mapped read-only. It raises an error if WF_LABELS is unset, if a label file
  is missing, if the shape or dtype is wrong, if a split name is unknown, or if the list is empty. There is
  no silent fallback to training on train only.
- `src/main.py`: when `full_labels` is present, `stage_fit` keeps the internal val exactly as before
  (the first 256 fold-0 train sequences, used as a monitor and for best-epoch selection). It trains on the
  rest of train plus every sequence of the listed splits. `max_train_seqs` (for smoke tests only)
  subsamples that union. `train_meta.json` gains `train_seqs_by_split`, and `train_seqs` stays the total.
  `stage_oof` refuses to run with `full_labels`. predict and export are unchanged.
- `src/train.py`: the loss gives NaN targets zero weight (identical to before when there is no NaN), and
  the internal val metric ignores NaN targets. When the view is used, the AR(1) input-constant fit logs how
  many of its sampled sequences came from each split.
- `src/features.py`: `fit_ar1` also returns the sampled indices, which is what the per-split log uses.
  The sample is drawn from the full training index set (512 sequences, seed 0), so the valid period is
  represented in proportion.
- `tests/test_concat_view.py`: checks that the view's indexing (scalar, arbitrary order, sorted, across
  parts, with slices, empty index, out of range) matches `np.concatenate` of the parts, on both in-memory
  arrays and memmaps. It also checks that BatchLoader over the view yields X and y that stay aligned, and
  that the NaN-masked loss equals the loss over finite targets only. Result: ALL OK.
  `tests/test_gru_innov.py` still passes (onnx vs torch 1.2e-7).
- Nothing derived from labels is written to disk apart from ckpt/model.pt, train_meta.json and the logs.

## Smoke test (dummy labels, GPU 0)
- `runs/full-xo-1/smoke/make_dummy.py` wrote dummy search_y/vault_y files with the real shapes
  ((1070|1873, 20000, 2) float32): random values times 0.5, every vault sequence NaN on steps 5000-5999,
  and search sequence 0 entirely NaN. It then checked that the view matches the per-split arrays at
  global indices 0, 9545, 9537, 9544 and 12479 (view shape (12480, 20000, 112), offsets [0, 9537, 10607, 12480]).
- `env WF_LABELS=runs/full-xo-1/smoke/labels python -m src.main all --config runs/full-xo-1/smoke/config.json`
  (epochs 1, max_train_seqs 96, val_seqs 32): train_seqs_by_split {train 72, search 8, vault 16}. The
  input constants were fit on 96 sequences, with the same split counts. Epoch 1 loss was 1.715 (finite,
  even with NaN rows in the batches). After that, predict wrote search and vault preds and export wrote
  submission/. All of it worked end to end.
- I then deleted the dummy labels, preds, ckpt and submission (the small config, train_meta and logs are
  kept in smoke/).
- Running the real config without WF_LABELS fails immediately with `RuntimeError: cfg.full_labels is set
  but WF_LABELS is not: run via bin/train_full`. With WF_LABELS pointing at a directory that lacks the
  files, it fails with `FileNotFoundError: full_labels: missing label file .../search_y.npy`. In both
  cases it fails before anything is written to ckpt/ or preds/. (These attempts added a few lines to
  runs/full-xo-1/logs/.)

## Expected real run
- train seqs = 9281 + 1070 + 1873 = 12224 (1.32x the parent's 9281), 6 epochs, internal val 256.
- The parent took about 47 s per epoch on 9281 sequences, so this run should take about 62 s per epoch
  if I/O scales the same way (search_X and vault_X may be cold in the page cache, so the first epoch may
  be slower). That gives about 6.5-8 min of fit, plus about 20 s of predict and the export: roughly
  10 min in total.
- Inference cost is unchanged (same architecture as the parent: 49.8 us/row, 0.84 MB).
- Note: training uses every finite vault target, including rows outside the official is_scored mask
  (those are masked only for scoring). This matches how the train rows are used.

Command (human): `/cluster/home/martnal/WunderFund/bin/train_full full-xo-1 0`
