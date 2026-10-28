# agg-sig2-1: sig-2 dual-clock event GRU (integrate-and-dump)

Parent: cons-gm1-1 (2x128 GRU, raw features, wmse loss, 8 epochs, bs 32, seed 2). Idea sig-2, operator
mutation, arm aggressive_rewrite, split_v2. git_ref 54a5185 on exp/agg-sig2-1, config_hash c57e326bc8bb.

**Provenance.** The original implementer trained, predicted and exported on 2026-10-25 (GPU 1), then hit
a usage limit before it committed or wrote record.json and this writeup. A second implementer finished
the run on 2026-10-28 and did not retrain. Checks:
- Every src/ and tests/ file has an mtime at or before 14:02:18. The `all` stage launched at 14:02:46.
- stdout.log and train_meta.json both show config_hash c57e326bc8bb.
- submission/solution.py is byte-identical to src/solution_event.py.
- Re-predicting internal val from ckpt/model.pt gives 0.42530, which is the best-epoch (5) val_wp in
  train_meta.json.

After the run, only scripts/explore/sig2_val_breakdown.py changed: it now runs on CPU and adds a
vault-activity reweighting.

## What changed and why
- New `src/models/gru_event.py` (`model: gru_event`).
  - **Slow clock.** A 1x64 GRU updates only on event rows. An event row is one where the i0 price
    columns 0-21 differ bitwise from the previous row; row 0 is always an event. The slow input is
    [x_s | 76-dim dump]. The dump summarises rows e+1..s since the previous event e:
    - log epoch length;
    - log counts of i1 price changes, i0 trades and i1 trades;
    - the mean i0 trade volume over trade rows;
    - the a2/a3 change;
    - the net i0 book-volume flow at the old prices;
    - the last volume delta at the event;
    - the mean volume delta.
  - **Fast clock.** The parent's 2x128 StackedGRU runs on every row. Its layer-1 input is
    [x_t | h_slow(t)] (176 dims), where h_slow is forward-filled from the last event at or before t.
  - **Training.** Training gathers the event rows into a padded compressed sequence, runs cuDNN on it,
    and scatters back by cumsum(event)-1. This is causal and matches the row-by-row inference exactly.
- `src/solution_event.py`: row-by-row inference. numpy accumulators and a bytes comparison for the event
  test, `slow.onnx` (one slow-cell step) only on event rows, and `model.onnx` (fast core) on every row.
  All state resets when seq_ix changes.
- `src/export.py`: optional `export_extra` / `solution_files` hooks on the StepWrapper. The parent's
  export path is unchanged for `gru`.
- `tests/test_gru_event.py` checks four things, all passed (stdout.log):
  - the torch dump matches a naive per-row reference (max diff 0);
  - causality (diff 0);
  - batch vs single sequence (1.2e-7);
  - exported ONNX row-by-row vs torch (1.5e-7).
- The loss, optimiser, schedule, seed and epochs are the parent's.

## Training curve (internal val: 256 fold-0 train seqs, all rows >= 99; NOT search)
| epoch | cons-gm1-1 val_wp | agg-sig2-1 val_wp | agg-sig2-1 train loss |
|---|---|---|---|
| 1 | 0.3831 | 0.3881 | 1.5269 |
| 2 | 0.4074 | 0.4121 | 1.4142 |
| 3 | 0.4116 | 0.4199 | 1.3910 |
| 4 | 0.4210 | 0.4246 | 1.3772 |
| 5 | 0.4248 | **0.4253** | 1.3625 |
| 6 | 0.4246 | 0.4245 | 1.3517 |
| 7 | 0.4260 | 0.4241 | 1.3444 |
| 8 | 0.4261 | 0.4231 | 1.3375 |

The child leads through epoch 5 (+0.005 to +0.008 at epochs 1-3), then peaks and declines while its
train loss keeps falling. The parent keeps improving to epoch 8. The extra slow pathway (188->64 GRU and
64 more layer-1 inputs) learns faster but starts to overfit after about 5 epochs. The best-epoch
checkpoint (5) was exported.

## Scorer results (given by the orchestrator; scored once before this record existed)
Search all rows 0.43154 vs parent 0.43126 (+0.0003). Masked search 0.55115 vs 0.55240 (-0.0013).
Search unit-reweighted to vault's mix (search_vault_mix) 0.48831 vs 0.48804 (+0.0003). By unit, the child
is ahead on 0.12543 (+0.006) and slightly behind on 0.24133 (-0.004). The 0.46854 and 0.65687 units are
within +-0.002. The scorer will add ci_vs_parent on the rescore.

## Kill-criterion assessment
Criterion: "Gain < +0.005 on both all-rows and masked search, and no gain >= +0.01 in the top activity
quintile or on the vault-activity-reweighted score."

Without search labels, the activity breakdown was computed on **internal val (train labels), not
search**, with `scripts/explore/sig2_val_breakdown.py` (log: logs/val_breakdown.json). It compares the
child against cons-gm1-1's checkpoint on the same 256 sequences. Activity is the per-row count of i0 price
changes in the last 1000 steps (I-6), with quintile edges 54/107/179/339 from internal val. The
vault-activity reweighting multiplies each internal-val row's |y| weight so that the quintile mix
matches vault. That mix was computed from vault features only (cols 0-21, rows >= 99, no labels):
vault quintile shares are 0.118/0.126/0.153/0.244/0.358, so vault is much more active.

| slice (internal val) | cons-gm1-1 | agg-sig2-1 | diff |
|---|---|---|---|
| overall (paired seq-bootstrap SE 0.0025) | 0.42610 | 0.42530 | -0.0008 |
| activity q0 (lowest) | 0.33364 | 0.33155 | -0.0021 |
| activity q1 | 0.38503 | 0.38391 | -0.0011 |
| activity q2 | 0.41696 | 0.41808 | +0.0011 |
| activity q3 | 0.47019 | 0.47047 | +0.0003 |
| activity q4 (highest) | 0.53639 | 0.53580 | -0.0006 |
| vault-activity-reweighted | 0.45223 | 0.45151 | -0.0007 |
| steps since last i0 change = 0 (20.8% of rows) | 0.49419 | 0.49837 | +0.0042 |
| since 1-4 (16.0%) | 0.47220 | 0.47193 | -0.0003 |
| since 5-29 (26.4%) | 0.43587 | 0.43549 | -0.0004 |
| since 30-99 (17.5%) | 0.40119 | 0.40040 | -0.0008 |
| since >= 100 (19.2%) | 0.35587 | 0.35172 | -0.0042 |

**Verdict: KILLED.** On search, all-rows is +0.0003 and masked is -0.0013, both far below +0.005. The
top activity quintile (-0.0006) and the vault-activity-reweighted score (-0.0007) show no gain of
+0.01 or more on internal val. The unit-level search_vault_mix moves only +0.0003. Caveat: the
activity-quintile and reweighted numbers come from internal val, not search, and from one seed.

## Cost
- Train: fit 484 s on one GPU (8 epochs at about 59 s each, against about 47 s for the parent), plus
  16 s to predict search and vault. Total about 0.15 GPU-h. The idea budgeted 0.5 GPU-h.
- Inference: the scorer measured 48.5 us/row (parent 32.7 us/row in its self-check). The random-init
  timing probe gave 44.5 us/row. Both are under the 60 us/row ceiling but add about 50% to the parent's
  cost. Parity max abs diff 1.4e-5, deterministic, artifact 0.94 MB (model.onnx 0.87 MB + slow.onnx
  0.20 MB).

## Surprises
- The slow state helps on event rows (since = 0, +0.0042) and hurts by the same amount in long quiet
  epochs (since >= 100, -0.0042). The two effects cancel. A forward-filled event state seems to give
  the fast GRU a sharper read of the new epoch, but in long epochs it is a stale input that the fast GRU
  over-trusts. If anyone revisits this, feed the slow state only to the head, or add a decay or gate on
  steps since the event.
- The activity effect has the opposite sign to the idea's premise: there is no gain in the
  high-activity quintile, which is where vault's extra mass sits.
- The early-epoch lead with a later peak suggests the dump features add fitting capacity rather than
  regime-invariant memory.
