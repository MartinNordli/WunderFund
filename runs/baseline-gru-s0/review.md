# Review: baseline-gru-s0 / -s1 / -s2 (setup baseline, 3 seed replicates)

Shared review for all three seeds (runs/baseline-gru-s1/review.md and -s2/review.md point here).
Reviewer: independent audit of setup code written by the orchestrator. Code audited at git ref 2e9179e.
No parent, so there is no gain_norm / CI to check. No reruns or ablations launched (these runs are the seed replicates).

**Verdict: accept_with_caveat (all three).** The pipeline is causal, uses only train-split labels, matches the
organizers' architecture, and the submission path matches the scored predictions. Caveats are about provenance
and statistics, not validity (see the end).

| seed | git_ref (record) | search_score | t0 / t1 | parity max abs | us/row | artifact MB | best_epoch |
|---|---|---|---|---|---|---|---|
| s0 | da17cfc | 0.416584 | 0.41899 / 0.41418 | 9.66e-6 (search, 4 seqs) | 32.86 | 0.680 | 7 |
| s1 | da17cfc | 0.417185 | 0.41847 / 0.41590 | 8.09e-6 (vault, 4 seqs) | 32.34 | 0.680 | 7 |
| s2 | da17cfc | 0.416580 | 0.41906 / 0.41410 | 8.53e-6 (search, 4 seqs) | 33.43 | 0.680 | 7 |

## 1. Idea match / code diff
- [x] Hypothesis "reproduce the organizers' vanilla 2x128 GRU on raw features" matches config (gru, hidden 128,
  layers 2, mse, full sequences, 8 epochs, bs 32, lr 1e-3 OneCycle, grad_clip 1) and src/models/gru.py.
- [x] Configs of the three seeds differ only in `seed` (config_hash differs accordingly).
- [x] `git diff da17cfc 2e9179e -- src/`: only src/train.py predict(), +4 lines that disable TF32 (cuda matmul and
  cuDNN) during prediction and restore it afterwards. `da17cfc..4a03938` carries that same change; `4a03938..2e9179e`
  has no src/ change. fit(), data, model and export code are byte-identical across all three refs.
- [x] Architecture vs starter/baseline/baseline.onnx: the exported graphs have the same op sequence
  (Transpose -> GRU(hidden_size, linear_before_reset) -> Squeeze -> GRU -> Squeeze -> Transpose -> MatMul -> Add), the same
  initializer names (onnx::GRU_163..165, onnx::GRU_183..185, onnx::MatMul_186, reg_head.bias), the same inputs
  (features, hidden_0, hidden_1) and outputs (prediction, next_hidden_0/1). File sizes 770,971 vs 770,975 bytes (the
  4 bytes are the "/model/" name prefix and producer string). nn.GRU(112->128) -> nn.GRU(128->128) -> Linear(128->2),
  no normalization.

## 2. Leakage
- [x] Future information: nn.GRU defaults to bidirectional=False; no conv/attention/windowing/normalization. Each
  batch row in predict() is a full independent sequence with zero initial state, so the batched output at step t
  depends only on steps <= t of the same sequence.
- [x] Target information in features: none; inputs are the raw 112 features only.
- [x] Fitting only on the train split: stage_fit loads `load_split("train")` only; split_indices takes val = first 256
  fold-0 train sequences, tr = the other 9,290 (train_meta: train_seqs 9290, val_seqs 256). Best-epoch selection uses
  val, which is train-split labels. search_X / vault_X are read only in stage_predict, after fit, and nothing is
  fitted on them (no scalers, PCA or pseudo-labels exist).
- [x] Loss mask: `steps >= WARMUP` with WARMUP = 99, so steps 0-98 are excluded (window=None, so burn_in does not apply).
  Matches need_prediction (false on steps 0-98).
- [x] seq_ix not used as a feature; it is used in solution.py only to reset state, which the rules require.

## 3. Label access
- [x] grep over src/ (2e9179e and da17cfc), runs/baseline-gru-s*/logs, logs_stdout.txt, config.json and
  submission/solution.py for the sealed dir, eval/, data/splits, split_v1, search_y, vault_y, is_scored: the only hit is a
  docstring in src/train.py:21 ("same formula as eval/metric.py"), not a file access.
- [x] data/dev/ contains no search_y / vault_y; data.load_split only exposes y for train.

## 4. Scorer and constraints
- [x] score.json exists for each seed with constraints_ok true, constraint_failures [], parity, runtime and artifact
  size (values in the table). Projected runtime 1,274-1,317 s, under the 2,700 s budget; peak RSS 127-130 MB; artifact
  0.68 MB.
- [x] Determinism: check_rowbyrow.json `deterministic: true`, errors [] for all three.
- [x] Same code path: submission/solution.py is byte-identical to src/solution_template.py; submission.zip holds
  solution.py + model.onnx at the root. Row-by-row ONNX vs stored batched preds max abs diff 8e-6 to 1e-5, well inside the
  2e-3 tolerance. That level is only reachable with the fp32 predict(); PARITY.md reports 1.2e-3 with TF32, so the stored
  preds were made by the fp32 code.
- [x] Step-wise contract: state reset to zero when seq_ix changes; state updated on every row including warm-up;
  returns None when need_prediction is false, otherwise float32 reshape(2). The ONNX states are explicit (1,1,128) inputs,
  so the export warning about batch size other than 1 in s2 stdout.log is harmless.
- [x] preds/search.npy and preds/vault.npy sha256 on disk equal preds_sha256 in score.json for all three seeds.

## 5. Significance / noise
- eval/noise.json: noise_std = 3.48e-4 = sample std (ddof=1) of the three scores (I recomputed it: mean 0.416783,
  deviations -2.0e-4, +4.0e-4, -2.0e-4). It is consistent with the records.
- No parent, so gain_norm, ci_vs_parent and significant do not apply.

## Caveats
1. Provenance: git_ref is da17cfc for all three, but not every artifact came from a clean checkout of that commit.
   s0/s1 were trained 9 s after da17cfc was committed, so those fits are da17cfc. Their preds were regenerated at
   00:06:51 and 00:07:19, before 4a03938 (00:08:24), so they came from an uncommitted working tree. s2 was trained
   (launched 00:06:18) and exported from that same uncommitted tree. Its best-epoch selection probably already used fp32
   val scoring. The committed diff and the 1e-5 parity show that the effective code equals 2e9179e. A later
   from-scratch rerun of s2 at 2e9179e should reproduce it, but bit-exactness is not guaranteed. Future runs should
   launch only from committed worktrees.
2. noise_std rests on n=3 (2 degrees of freedom). Its 95% interval is about [0.52x, 6.3x] the estimate, roughly
   1.8e-4 to 2.2e-3. Seed noise (3.5e-4) is also ~17x smaller than the per-run search_se (5.8e-3). So the 2x noise_std
   gate (7e-4) is permissive, and in practice the paired bootstrap CI decides significance. Consider adding seeds to
   noise.json when replicates of a later best become available.
3. Search uses all required rows (21.1M rows). The official metric and the vault use only is_scored rows (9.5% of
   valid). This explains why search (0.417) and the published baseline on valid (0.617) are on different scales. Search
   ranks candidates only to the extent that the two row populations agree. This is a protocol-level choice and not a
   defect of these runs.
4. Minor code notes (not blocking): predict() restores TF32 without try/finally. solution.py has no non-finite input
   guard; the organizers' baseline raises on such input, and the data is documented as finite.

Lessons: L-1 (fp32 vs TF32 prediction parity).
