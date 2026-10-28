# Progress (handoff file: fixed sections)

## Current best
- xo-gm1-sig4-1 (reviewed accept_with_caveat 2026-10-28, L-9). Innovation gain on a wmse trunk over 3 seeds:
  +0.0025 / +0.0086 / +0.0076, mean +0.0062 (seed sd 0.0033); this node is the best seed (3-seed mean 0.4368).
  Early internal-val peak (epoch 5-6) at all seeds: regularisation is a cheap next mutation. Expected LB ~0.652
  (< 0.66): not submitted. Seed ensembling is over the time budget until the L-8 speed work is done.
  Old resume note: xo-gm1-sig4-1 = sig-4 code (6a73f0a,
  innovation inputs + event bits) with wmse loss. Search 0.43883 (+0.0076 vs cons-gm1-1, CI [+0.0041,
  +0.0111]), masked 0.5566, 45.7 us/row, 0.84 MB. Gains are additive. GPU 1: agg-sig2-1 (sig-2 on cons-gm1-1).
  RESUME (session hit its usage limit 2026-10-25): check runs/xo-gm1-sig4-1/review.md and record.json
  (reviewer_verdict), then bin/score rev-xo-s0 and rev-xo-s1 if their preds exist; check runs/agg-sig2-1 for
  record.json/writeup.md and bin/score it. Surprise threshold changed 2026-10-28 (human approved): |move vs strongest parent| > 0.010, in
  scripts/select_next.py, protocol section 6/8 and the run-experiment skill; xo-gm1-sig4-1 (+0.0076) is no surprise.
- cons-gm1-1 (2026-10-25): 2x128 GRU, raw features, |clip y|-weighted MSE (config-only change from the
  baseline). Search 0.43126, masked 0.5524; seeds 0/1/2 = 0.43125/0.42928/0.43126 (mean 0.4306), each
  +0.017..+0.021 over its same-seed mse parent with CI excluding 0. Reviewer accept_with_caveat (L-5).
  33.5 us/row, 0.68 MB. Previous best below.
- split_v2: baseline-gru-v2-s2 search 0.41276 (3-seed mean 0.41167, noise_std 0.00114, bootstrap SE
  0.0059). Same code/config as the v1 baseline; reviewer verdict inherited (provenance_note in record).
- split_v1 (superseded, split_version 1, not valid for the loop): baseline-gru-s1 search 0.41719
  (3-seed mean 0.41678, noise_std 0.00035), reviewer accept_with_caveat. Vanilla 2x128 GRU, raw features, MSE, 8 epochs (about 7 min on one H100).
  33 us/row, about 1,300 s projected test runtime, 0.68 MB zip. Vault score sealed.
- Public LB: cons-gm1-1 = 0.64602 (reported 2026-10-28; +0.0151 over baseline-gru-s0 = 0.63097, matching
  its search gain). Leader 0.67406 on 2026-10-25. Details: notes/submissions.md.
  Human rule (2026-10-28): next submission only when the expected LB is >= 0.66 (~search 0.445 at the 1:1
  ratio seen so far), or when the comparison is needed. xo-gm1-sig4-1 (expected ~0.654) is not submitted.

## Running
- 2026-10-28 session (Slurm 25812517, 2 x H100 free). Scored: rev-xo-s0 0.43373 (+0.0025 vs rev-gm1-s0, CI
  [-0.0017, +0.0065]), rev-xo-s1 0.43781 (+0.0086, CI [+0.0054, +0.0115]), agg-sig2-1 0.43154 (~+0.0003 vs
  cons-gm1-1, CI [-0.0035, +0.0040]): sig-2 KILLED (event +0.004 / quiet-stretch -0.004 cancel; reviewer running).
  Seed reruns rev-gm1-s0/s1, rev-xo-s0/s1 relabelled strategy_arm "verification" (they skewed the arm stats).
- Dispatched 2026-10-28 ~11:50 (select_next logged): GPU 0 con-sig3-1 = contrarian sig-3 (quiet-row time
  compression augmentation) on cons-gm1-2 (f7b3921); GPU 1 agg-hft2-1 = aggressive_rewrite hft-2 (move decoder
  + decoded-path features, CPU decoder probe first, AUC < 0.70 kills) on xo-gm1-sig4-1 (6a73f0a).
  Results: con-sig3-1 0.43233 (+0.0007 vs cons-gm1-2, CI [-0.0005, +0.0019]); agg-hft2-1 0.43978 (+0.0009 vs
  xo-gm1-sig4-1, CI [-0.0022, +0.0041], decoder AUC 0.996 but the premise is false: innovations already carry the
  moves). Both below their +0.005 kill lines; reviewer running for both.
- Scorer timing fix committed (human approved 2026-10-28); rev-xo-s0/s1 and agg-sig2-1 rescored, constraints ok.
- Dispatched ~12:35: cons-ep6-1 (GPU 0, seed 2, parent xo-gm1-sig4-1) and cons-ep6-2 (GPU 1, seed 0 replicate,
  parent rev-xo-s0): epochs 8 -> 6 on the innovation+wmse model, config-only, code 6a73f0a via env -C
  wt/xo-gm1-sig4-1. Replaces select_next's conservative crossover cons-gm1-2 x xo (= pooled-Pearson aux, L-6 null).
- Three event-time ideas in a row (sig-2, sig-3, hft-2) gave ~0 on top of wmse + innovations. Plateau flag at 5.
- cons-ep6-1/2 (epochs 6): -0.0001 / +0.0035 vs same-seed 8-epoch, equal within noise, 23% faster training;
  reviewed accept_with_caveat, L-13: 6 epochs is the default for gru_innov children and ensemble members.
  Best stays xo-gm1-sig4-1 (agg-hft2-1's 0.43978 is +0.0009 n.s., killed and slower: never prefer it as parent).
- cons-wd-1/2 (weight_decay 0.1, 8 epochs): -0.0001 / +0.0005 vs same-seed parents: null. Review pending.
- APPROVED 2026-10-28: train + search + valid LB probe. Human chose a new launcher bin/train_full (written,
  uncommitted, needs the human's review + chmod +x; mounts only labels/search_y.npy and vault_y.npy ro, run ids
  full-*, fixed command). Run full-xo-1 (xo-gm1-sig4-1 code, epochs 6, seed 2, "full_labels"), implementer
  adding the code path in wt/full-xo-1 (smoke test with dummy labels). Then the human runs
  `bin/train_full full-xo-1 0`, I bin/score it (packaging/timing only; its search/vault scores are in-sample),
  and the human submits. split_version "full" keeps it out of the loop.
  DONE 13:12: trained (624 s, best epoch 5, internal val 0.4388 vs 0.4360 for cons-ep6-1), bin/score ok (47 us/row,
  parity 1.2e-5). Zip ready; waiting for the human's LB submission.
- 2026-10-28: full-xo-1 TIMED OUT on the LB (3720 s). Not a regression: same cost as xo-gm1-sig4-1 (+2%), which
  was itself at the limit. The platform CPU is ~2.1x slower than ours (L-14). Local budget ~32 us/row (scorer constraint
  still says 2700 s local; changing it needs the human). gru_innov models (44-47 us/row) need the L-8 speed work first.
  APPROVED + DONE same day: eval/run_eval.py PLATFORM_FACTOR = 2.15 (runtime_s is now projected platform time;
  older records hold local time). Fast gru_innov path on exp/speed-1 (052f728, wt/speed-1): lean 4-node ONNX,
  IOBinding ping-pong, fused front-end; 44 -> 29 us/row, parity 3e-6. Branch new gru_innov children from 052f728
  (or merge it). full-xo-1f = full-xo-1 re-exported: scored 31.1 us/row, 2634 s platform, constraints ok; zip ready
  for the human's LB submission. LB full-xo-1f = 0.65102 (well inside the time limit): +0.0039 vs xo-gm1-sig4-1,
  below the ~0.005 readable delta (I-22): full-data training is suggestive, not established. Best LB so far.
  CORRECTION: platform wall times (human) give a factor of ~1.3, not 2.15; the full-xo-1 timeout was a platform
  outlier (L-14 correction). PLATFORM_FACTOR 1.4 (budget ~49 us/row local) approved and set the same day. Remaining cost: ORT core 21 us, front-end 5 us, loop 1.3 us (runs/speed-1/micro.py).
- Anomaly-hunter (I-18..I-22): innovations are not OOD on vault (more events, same size; only i1 volume
  innovations 1.4x). Weak LB transfer = smaller gain on mask-like rows (masked/all 0.55-0.77) + LB noise (~1 SE).
  Selection rule I-22: chain CI on search as the gate, masked gain as the expected LB size, flag masked/all < 0.7,
  ignore single LB deltas < ~0.005.
- LB 2026-10-28: xo-gm1-sig4-1 = 0.64717 (human submitted), only +0.0012 over cons-gm1-1 (search +0.0076,
  masked +0.0042). Search-to-LB transfer dropped from ~1x (wmse) to ~0.15-0.3x (innovations). Per protocol a
  drop in that correlation goes to anomaly-hunter.
- Scorer timing artefact found: eval/run_solution.py:52 np.ascontiguousarray on a contiguous float32 memmap is a
  view, so cold network-FS page reads land inside the timed loop (rev-xo-s0 same seqs: 70.4 cold vs 45.4 warm
  us/row). rev-xo constraint failures are this artefact. Fix (copy before timing) is a frozen-code change: ask human.
- split_v2 rebuild done by the human (2026-10-25 10:16; train 9537, search 1070, 0 NaN), committed 7dfb353.
  Loop scripts now count only records with split_version == data/dev/meta.json (v1 baselines tagged 1).
- Wave 1 (2026-10-25): implementer on GPU 0 runs cons-gm1-1 (wmse) then cons-gm1-2 (wmse + 0.1 pooled
  Pearson); implementer on GPU 1 runs spec-sig1-1 (lattice head + f* decode; also preds/search_ep.npy ablation).
  Parent baseline-gru-v2-s2 (7dfb353). Then: bin/score each, reviewer, journal.
- spec-sig1-1 scored: search 0.41583 (+0.0029, chain CI [-0.0045, +0.0098]), masked 0.5380 (+0.0024),
  0.469 group -0.024, 0.657 group +0.011, 44 us/row. Meets kill criterion; reviewer running.
  First measured paired chain-level SE of a difference: ~0.0037, so only gains >~0.007 resolve.
- GPU 1 now: cons-sig4-1 (sig-4 innovation inputs + event bits), implementer running.
- cons-gm1-1 (wmse, config only) search 0.43126 (+0.0184, CI [+0.0124, +0.0242]), masked 0.5524 (+0.017);
  cons-gm1-2 (+0.1 pooled Pearson) 0.43165, indistinguishable. Candidate new best = cons-gm1-1 (simpler).
  gain_norm 16 > 3 = protocol surprise -> reviewer audit + seed reruns (rev-gm1-s0/s1 on GPU 0), then
  checkpoint 4 with the human; then LB submission of runs/cons-gm1-1/submission.zip if the audit passes.

## Next (after checkpoint 1 decisions)
1. D1 approved (2026-10-25): split_v2 drawn from features only (runs/split-v2/split_v2_report.json).
   Links = rarity-weighted exact-equality score >= 120 (cross-period null max 101.5) UNION I-11 strict L1
   matches. 1967 chains (max 67 seqs). Search 1070 seqs / 203 chains, train 9537, folds grouped by chain.
   0 search<->train and 0 cross-fold links by either detector (v1: 729 search<->train). Best sub-threshold
   candidates at chain ends cross search/train 325x vs 328.7 at random, so no gap sequences were dropped.
   DONE 2026-10-25: rebuild, split_v2.json committed, 3 seeds retrained and scored, noise_std reset.
   Search dropped only 0.005 (0.4168 -> 0.4117) despite removing train neighbours; noise_std rose 3x
   (3-seed estimate, itself noisy).
   D2 approved by the human 2026-10-25 and implemented (commit 0e2e130, eval/test_d2.py); v2 baselines
   rescored, search_score bit-identical. Chain SE 0.013 vs sequence SE 0.006. Vault-mix reweighted search
   ~0.469. Per unit (0.125/0.241/0.469/0.657): ~0.588/0.516/0.376/0.244, so the large-unit groups (80% of
   search seqs) are the weak spot. Open: the paired chain-level SE of a difference is not yet measured
   (the first child run will show it); if ~2x the old 0.0013, only gains >~0.005 resolve. If approved, it should include chain-level bootstrap on search (search_chain in
   split_v2.json): sequences within a chain are correlated, so sequence-level resampling understates the SE.
2. Vault mask is in data/dev/vault_mask.npy (D4 done, 2026-10-25). Anomaly-hunter I-7 pass done (I-13..I-17,
   commit 85e7d91): no deterministic rule; feature emulator g_A (AUC 0.90) explains the 0.41 -> 0.617 gap
   within ~0.04. Candidate: runs/anomaly/search_mask_candidate.npy (variant A, raw features only).
   Human decisions 2026-10-25: D5 YES (secondary only), D6 NO (no g-weighting in training for now),
   D7 YES, low priority. D5 done: eval/search_mask_emulated_v2.npz frozen (382e75d); v2 baselines
   search_masked 0.5346/0.5358/0.5356 (anomaly-hunter predicted 0.535). Next: ideation round 1.
   Original framing: D5 freeze it as a SECONDARY scorer diagnostic (note: eval/run_eval.search_mask() would
   make eval/search_mask.npy the PRIMARY mask, so this needs a small scorer change, not just copying the
   file); D6 training-row weighting by g (close to D4's ban); D7 scorer-side label-dependence check on vault.
3. Ideation round 1 DONE 2026-10-25: 20 ideas in notes/ideas_incoming.jsonl (gm/hft/sig/deny), novelty
   filter run (no pair > 0.85, no judge). Semantic clusters the embedding missed: distributional lattice
   head + f* decode = gm-2/hft-3/sig-1/deny-4 head; event-clock GRU = hft-5/sig-2. CHECKPOINT 2 PASSED
   2026-10-25: human approved the portfolio (notes/ideas.jsonl, waves 1-4) and the 70/30 explore share.
   gm-3 approved for the final week only; gm-4 allowed (outside D6); sig-5 rejected (D6 spirit); gm-5 CPU
   part now, vault fitting with gm-3.
4. Research loop via scripts/select_next.py and .claude/skills/run-experiment.

## Open questions
- Legality: the retrieval search surfaced a participant write-up for THIS competition (github.com/dozken/wunder,
  jy447.github.io). Nobody opens or uses it; every strategist brief says so (2026-10-25).
- D1-D4 in the setup report below.
- Search is in-distribution with train (adversarial AUC 0.47) but the vault is not (0.99). The search-to-LB
  correlation must be tracked from the first experiments.
- The Slurm allocation (job 25783563) ends 2026-10-25 07:34 CET. The next session needs a new allocation
  with 2 GPUs. Everything is resumable from the repo.

## Last checkpoint
- Checkpoint 1 (setup) reached 2026-10-25 ~01:40 CET; awaiting human.

---
# Setup report (2026-10-25)

## Done (definition of done, protocol section 10)
| item | status | evidence |
|---|---|---|
| files, agents, skills, scripts, sandbox, hooks committed | done | git log; .claude/; scripts/tests/test_loop_scripts.py (14 checks pass) |
| metric parity | exact: 0.6170522890 vs published 0.617052 (official code diff 0.0) | eval/PARITY.md section 1 |
| prediction-path parity | 8e-6 to 1e-5 max abs diff (batched GPU vs row-by-row ONNX) | runs/baseline-gru-s*/score.json |
| isolation test | passed twice (general-purpose, then implementer type): all label reads and out-of-scope writes blocked | eval/PARITY.md section 3; runs/isolation-test*/ |
| SubagentStop hook | live-verified: blocks an implementer finish that lacks files (exit 2) | runs/hooktest2/, runs/_hook_events.jsonl |
| splits frozen | split_v1 (search 1061 random train seqs, vault = official valid 1873, 5 OOF folds) | data/splits/split_v1.json |
| noise floor | noise_std 0.00035 (3 seeds); single-score bootstrap SE 0.0058; paired SE of a difference ~0.0013 (explorer) | eval/noise.json |
| data card / insights | done | notes/data_card.md, notes/insights.md (I-1..I-12) |
| baseline scored, reviewed, submitted | search 0.4168, LB 0.63097 | runs/baseline-gru-s*, notes/submissions.md |

Inference cost: the official baseline takes 33.8 us/row on one pinned Xeon 8470 thread, and our GRU 32-33
us/row. Budget: 2,700 s = 68.5 us/row locally. Local-to-platform CPU speed is uncalibrated, because the LB did
not report a runtime.

## Key facts (details: data_card, insights)
- Targets t = u*k: 4 per-sequence units (0.657/0.469/0.125/0.241), integer k, 21.9% exact zeros (weight 0).
  t0/t1 = shared cost part + direction part (corr -0.73).
- Train vs vault adversarial AUC 0.99 (vault: more book activity, heavier large-unit mix). Train vs search 0.47.
- I-11: sequences are consecutive cuts of continuous streams. 55.7% of search sequences have a train
  neighbour, but the vault has 0 links to train/search, so the vault is a separate period and search is
  optimistic.
- I-1: |clip(y)|-weighted loss gives +0.014 to +0.016 for reference predictors. The baseline uses plain MSE.
- I-6/I-7: covariate shift explains about +0.08 of the 0.417 (search) to 0.617 (masked vault) gap. The
  remaining ~0.12 points to what is_scored selects (event-adjacent moments?). Confirming needs the mask.

## Decisions for checkpoint 1
- D1 (I-11, split design): recommended: re-split now to split_v2, before any experiment exists.
  - Group sequences into adjacency chains (features only, no labels).
  - Draw search as whole chains, with a 1-sequence gap to train, so search, like the vault, has no temporal
    neighbours in train.
  - Cost: rebuild data/dev (~3 min), 3 baseline seeds (~25 min), and reset noise_std.
  - Alternative: keep split_v1 and add a scorer diagnostic on the 44% of search sequences without a train
    neighbour (about 470 sequences, noisier).
- D2 (scorer diagnostics, frozen-code change): add search WP per unit group, search WP reweighted to the
  vault's unit mix, and (if D1 keeps v1) the no-neighbour subset. Selection rules stay on the primary search
  score.
- D3 (mode): holdout mode (explorer: the paired SE ~0.0013 resolves ~0.003 gains; CV costs 5x). Significance
  = gain > 2x noise_std AND sequence-level paired-bootstrap 95% CI excluding 0. In practice the CI binds.
- D4 (vault mask, decided: publish): the human copies vault_mask.npy into data/dev (command given in
  chat). Use is restricted to analysis and defining a search mask, never as a training target or for fitting
  on vault rows.

## Deviations from protocol defaults (see CLAUDE.md)
- Sequence-level (not row-level) paired bootstrap.
- No local test predictions (the test set is hidden). The submission/ dir is the deployable.
- Lazy OOF.
- The implementer's report file is named writeup.md, because the harness blocks subagents from writing report*.
- The setup-phase explorer/anomaly-hunter/reviewer ran as general-purpose agents following
  .claude/agents/*.md, because custom types load only at session start.
- Infrastructure (src/ baseline pipeline, scorer) was written by the orchestrator during setup and audited by
  an independent reviewer.
