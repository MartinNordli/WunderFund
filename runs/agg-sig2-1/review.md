# Review: agg-sig2-1 (sig-2, dual-clock event GRU with integrate-and-dump, aggressive_rewrite)

Reviewer verdict: **accept_with_caveat**. The audit is clean: causal, no leakage, no label access, parity 1.2e-5,
deterministic. The kill is **confirmed**: no gain over the parent on search, masked, internal val or any activity
slice. Caveats: (1) constraints_ok=false is the known scorer timing artefact, not model cost; (2) provenance was
reconstructed after an interruption (checks below pass); (3) one seed. Lessons: L-10 (new). Also cited: L-4, L-7,
L-8, L-9.

Parent: cons-gm1-1 (5e0f98e, wmse 2x128 GRU, seed 2). Run: 54a5185 on exp/agg-sig2-1 (wt/agg-sig2-1, HEAD = git_ref,
clean). Current best: xo-gm1-sig4-1 (0.43883).

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | Pass. Config = parent + `model: gru_event`, `slow_hidden: 64`; loss wmse, lr, schedule, 8 epochs, bs 32 and seed 2 are the parent's. src/ diff 5e0f98e..54a5185: new src/models/gru_event.py and src/solution_event.py, registry entry, and an opt-in `export_extra`/`solution_files` hook in src/export.py (no effect on `gru`). The 1x64 slow GRU updates only on i0 price-change rows (cols 0-21 bitwise, row 0 forced), reads [x_s \| 76-dim dump], and its state is forward-filled into layer 1 of the 2x128 fast GRU (176 inputs). This is what sig-2's hypothesis describes. |
| Causality, torch path | Pass. `_changed` compares row t with t-1 only (False on row 0). The dump uses x[pos], x[pos-1] and x[prv] with prv < pos, and cumsum differences C[pos] - C[prv] = sums over rows e+1..s. Both nn.GRU (slow and fast) are unidirectional. The forward fill gathers hs[cnt(t) - 1], the slow state after the last event <= t. Padded slots (pos = T-1) come after all real events of a sequence and are never gathered (slot <= real count - 1), and a unidirectional GRU cannot carry them backward. No per-sequence normalisation and no fitted constants. tests/test_gru_event.py: perturbing the future changes past outputs by 0.0. |
| Causality, solution path | Pass. Byte offsets match the columns (0:88 = cols 0-21, 192:208 = i0 dv 48-51, 208:296 = i1 p 52-73, 400:416 = i1 dv 100-103). Counters and the trade-volume sum are updated before the event test, so on an event row they cover rows e+1..s, as in torch. xp is the previous row's bytes. Row 0 gives dump = 0, as in torch (L = 0, all diffs 0). All state (fast, slow, accumulators, xe, t) resets on a seq_ix change. seq_ix is used only for that reset. |
| Torch = solution | Pass. Tests: dump vs naive per-row reference max diff 0, batch vs single 1.2e-7, ONNX row-by-row vs torch 1.5e-7 ("ALL OK" in stdout.log). Scorer parity on 4 search seqs: 1.2e-5, deterministic true. |
| Fitting outside train / target in features | Pass. No fitted statistics. src/train.py is unchanged, so fitting stays on train minus the 256 internal-val seqs. The features are x only. scripts/explore/sig2_val_breakdown.py reads vault features (cols 0-21, no labels) to get an activity-quintile mix for a diagnostic reweighting of internal val. That is post-hoc evaluation, not model fitting, so it is acceptable. |
| Label access | Pass. The diff (src/, tests/, scripts/explore/) has no secure-dir, sealed, eval/, data/splits/, search_y or vault_y references. launch.log shows only eval/run_solution.py on vault features (probe_sub timing) and the scripts named in the writeup. |
| Scorer and constraints | score.json is present. Parity 1.2e-5, artifact 0.94 MB, peak 130 MB. constraints_ok=false: "projected runtime 2833 s > 2700 s" (71.9 us/row). **Measurement caveat, not a model failure:** eval/run_solution.py:52 `np.ascontiguousarray` returns a view of the contiguous float32 search memmap, so cold pages are read from the network filesystem inside the timed loop. The same artefact appears in runs/tools/timing_revxo0_cold.json (70.4 us/row) vs timing_revxo0_warm.json (45.4), and in runs/xo-gm1-sig4-1/review.md (Timing note). sec_per_seq here varies 1.16-1.71 s across 4 seqs, which fits IO noise. The run's own vault self-check read 48.5 us/row (projected ~1910 s), under budget. The model costs about +16 us/row over the parent (32.7). |
| Provenance | Pass with caveat. Trained, predicted and exported 2026-10-25 14:02:46 (launch.log, gpu 1), config_hash c57e326bc8bb in both stdout.log and train_meta.json. Committed 2026-10-28 without retraining. submission/solution.py is byte-identical to `git show 54a5185:src/solution_event.py` (cmp, checked by the reviewer). Implementer checks: src/ mtimes precede the launch, and re-predicting internal val from ckpt/model.pt reproduces val_wp 0.42530. Only scripts/explore/sig2_val_breakdown.py changed after the run, and it is not on the training or inference path. |
| Significance | vs parent: search 0.43154 vs 0.43126, +0.0003 = 0.25 noise_std, paired chain CI [-0.0035, +0.0040] (sd 0.0019), not significant. Masked 0.55115 vs 0.55240, -0.0013. search_vault_mix +0.0003. Per unit: +0.006 / -0.004 / within +-0.002. vs current best xo-gm1-sig4-1: -0.0073 search (-6.4 noise_std), -0.0055 masked (no paired CI). |

## Kill criterion: confirmed
The criterion is a gain < +0.005 on all-rows and masked search, and no gain >= +0.01 in the top activity quintile
or on the vault-activity-reweighted score. Every leg fails clearly:
- search +0.0003 and masked -0.0013;
- internal val -0.0008 (seq-bootstrap SE 0.0025), top activity quintile -0.0006, vault-activity-reweighted -0.0007.

The activity numbers are from internal val (256 train seqs, one seed), not search, but they sit nowhere near +0.01.
The idea's premise, that the gain lives in high-activity regimes, gets the wrong sign: the only positive slice is
q2 (+0.0011).

## Where it helps and hurts (internal val, one seed, no slice CI)
- Rows with steps since the last i0 price change = 0 (20.8% of rows): +0.0042.
- Since >= 100 (19.2%): -0.0042. The middle buckets are within +-0.001.

The slices are about 20% of the rows each, so their SE is larger than the overall 0.0025. Treat each one as
about 1-2 SE, which is a hypothesis and not a measured effect. The reading is that a held slow state sharpens the
fast GRU at the event and becomes a stale, over-trusted input deep in quiet epochs. This matches what sig-2
predicts would need a decay or gate on steps since the event.

## Training curve
The child leads internal val by +0.005 / +0.005 / +0.008 at epochs 1-3. It peaks at epoch 5 (0.4253) and falls
to 0.4231 by epoch 8 while train loss keeps falling. The parent rises to epoch 8 (0.4261). This is the same
epoch-5 peak that the innovation models showed (L-9). A second input pathway on this trunk speeds up early
fitting and then overfits under the 8-epoch lr 1e-3 schedule.

## Comparison with the current best (the comparative lesson)
Both this run and xo-gm1-sig4-1 add change information to the same wmse 2x128 GRU at a similar cost (+16 vs
+13 us/row):
- xo-gm1-sig4-1 adds a per-row, step-clock difference: AR(1) innovations plus change bits on every row. Gain
  +0.006 (3-seed mean, L-9).
- agg-sig2-1 adds a per-epoch summary that is updated only on events and held in between. Gain +0.0003.

Recorded as L-10.

## Recommendation
- Do not carry gru_event forward as is. It is dominated by xo-gm1-sig4-1 on both score and cost.
- If sig-2 is revisited, the only lead is the event-row gain:
  - feed the slow state with an explicit steps-since-event decay or gate, or only to the head;
  - put it on top of the innovation model, not the raw GRU;
  - use a schedule that stops at about epoch 5;
  - measure it against xo-gm1-sig4-1 with 2 seeds (L-9), since the expected effect is below the ~0.003 paired sd (L-4).
