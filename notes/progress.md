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
- 2026-11-06 session (human: "du kan fortsette"). Host idun-login1 = LOGIN NODE, no Slurm allocation, no GPU
  (nvidia-smi fails, also through bin/launch). GPU work (cons-crop-1 re-dispatch, any training) is BLOCKED until the
  human starts the session inside a GPU allocation. 9 days to the deadline (2026-11-15).
  Round 4 lenses a/b/e/deny were re-spawned, then STOPPED by the human before returning (human moves the session
  to the GPU node). RESUME there: same steps as the 2026-10-31 resume note below (cons-crop-1 re-dispatch,
  re-spawn all four round-4 lenses, novelty filter + selection).
- 2026-10-31 session (Slurm 25849720, idun-07-06: 2 x A100 40GB, shared Xeon Gold 6248R, load ~20).
  HUMAN GOAL (2026-10-31): keep looping without stopping until a candidate has expected LB >= 0.66.
  TIMING CAVEAT: this node's CPU is ~2.4x slower than the 8470 reference, so bin/score us_per_row/constraints are
  invalid here (same-graph models: 73-74 vs 30.5 us/row). Training-only changes inherit their parent's timing;
  anything with a new inference graph must be re-timed on an 8470 node (or calibrated) before it ships.
  - Scored the xo-lvwd verification: xo-lvwd-1-rs (s1, full recipe) 0.43768 / masked 0.5579 vs rev-xo-s1
    0.43781 / 0.5583 (-0.0001 / -0.0004); xo-lvwd-2-abl (s0, level loss only, 8 ep) 0.43336 / 0.5557, -0.0056 vs
    xo-lvwd-2 (CI [-0.0094, -0.0022]), -0.0004 vs rev-xo-s0. 3-seed recipe gain vs 8-ep bases +0.0010/+0.0053/
    -0.0001 (masked +0.0030/+0.0026/-0.0004): not a new best. Reviewed accept_with_caveat (all 4), L-17: judge
    regularisers at the 6-epoch final checkpoint. NEW DEFAULT for gru_innov children/members: 6 epochs + level
    loss (level_lambda 0.5-1.0, code exp/cons-level-1 ae2e444); DropConnect not default.
  - select_next (2 decisions, both robust_simple; parents cons-ema-1, rev-xo-s0). OVERRIDE of the parents: use the
    cons-ep6-1 recipe (seed 2, 6 ep) on 970f168 instead, since cons-ema-1 = EMA null (L-16) and rev-xo-s0 = weak
    8-epoch draw (L-13). GPU 0 rs-gm4-1 = gm-4 covariate-shift sequence weights (tau 0.5, ESS >= 2000);
    GPU 1 rs-c5-1 = c-5 SAM rho 0.05. Kill: masked gain < +0.003 (gm-4) / < +0.002 (c-5).
  - Ideation round 3 (plateau, 19 since a significant gain): context notes/retrieval/2026-10-31-context.md;
    retrieval brief running.
  - GPU 1 is BROKEN on this node (CUDA OOM at context creation, 0 MiB used). Only GPU 0 runs; one GPU job at a time
    (rs-gm4-1 uses ~38 GB). Needs a new allocation or an admin to get 2 GPUs again.
  - rs-c5-1 (SAM) 0.43634, -0.0024 vs cons-ep6-1 (CI [-0.0044, -0.0005]), masked -0.0002: KILLED (review pending).
  - Round 3 done: brief + lenses c/d/e/deny in notes/retrieval/2026-10-31-*.jsonl, novelty max cos 0.71 (no judge);
    c-8 merged into e-2 (both MIMO). Selected: e-2 MIMO, d-6 sentinel hygiene, d-7 hindsight-teacher targets,
    d-8 output smoothing, c-9 output map, deny-13 episodic cache (low-p pick). Ask human: c-6 (domain tag + LB pair),
    d-9 / F1.2 (mask-dependence slope test on vault), c-7 (rate guard).
  - Speed probes (runs/probe-jax/notes.md): JAX dead (~95 us one member); int8 LSTM 0.74x a GRU core;
    ONE GRU core at batch K=4 costs ~1.5x K=1 -> shared-weight members (e-1/e-5) are affordable, distinct ones are not.
  - Dispatched ~03:40: cons-e2-1 (MIMO K=3, waits for GPU 0 to free), pp-d8-1 (CPU, output smoothing on
    cons-level-1), con-deny13-1 (CPU, contrarian arm; select_next parent con-sig3-1 overridden by cons-level-1).
    New parent for gru_innov children: cons-level-1 (ae2e444, 0.43978 / masked 0.5580).
  - Results ~04:00-06:30: rs-gm4-1 -0.0057 (L-18), con-deny13-1 gate fail, pp-c9-1 +0.0001, pp-d8-1 betas 0,
    cons-e2-1 MIMO K=3 -0.0062 (heads starved at H 128). All KILLED. Post-hoc output maps are dead (3/3).
  - ROUTE TO 0.66 (composite, 2026-10-31): full-data retrain (+0.004 LB measured) + deployable 2-seed pair
    (~+0.003 masked) + level loss (~+0.001) ~= 0.659. Needs a pair inside 49 us/row: testing a 2x112 low-rank-r64
    member (tuned-lr112-1; pair bytes = the 2x96 pair, 31.6 us on the 8470). Then: second seed, pack, and a
    train_full of both members (+ valid x3 oversampling per L-18) -> needs the human (bin/train_full + LB).
  - cons-d6-1 (sentinel hygiene) 0.43789, -0.0019 vs cons-level-1 (CI [-0.0040, +0.0003]), masked -0.0007: KILLED
    (review pending).
  - 07:00-07:40: pp-e5-1 (test-time block masks) gate fail; tuned-lr112-1 (2x112 r64 member) 0.43751, -0.0023 vs
    cons-level-1 (CI [-0.0046, +0.0000]), masked -0.0025: KILLED. Shrunk members (2x96, 2x112 r64) lose as much as a
    pair gains, so the deployable-pair leg of the 0.66 route is gone. Left: d-7 (running, GPU 0), full-data retrain
    (+0.004 LB), and the human decisions (c-6, F1.2).
  - RESUMED 13:20 (human: "ja, fortsett"). GPU 1 WORKS AGAIN (torch matmul test ok), so 2 jobs run.
    select_next 13:26: conservative on xo-lvwd-1, plateau flag (6 since a significant gain). Dispatched:
    GPU 0 cons-d7-1 = d-7 hindsight-teacher targets on cons-level-1 (ae2e444), stage-0 teacher gate (+0.05 WP) first.
    GPU 1 ts-e1-1 = e-1 BatchEnsemble K=4 (shared GRU weights, rank-1 input scales/biases, per-member heads) on
    cons-level-1 (ae2e444), arm tuned_specialist as the plateau fork. OVERRIDE of select_next's parent xo-lvwd-1:
    L-17 makes cons-level-1 (6 ep + level loss) the default parent; xo-lvwd-1 is +0.0001 n.s. and 8 epochs.
    Reason for e-1: the only remaining deployable variance lever (shrunk pair closed; K=4 shared core ~1.5x).
    Reviewer (CPU) on the 18 scored runs without a verdict, cons-level-1/2/3 audited fully.
  - cons-d7-1 (d-7) scored ~14:15: 0.39450, -0.0453 vs cons-level-1 (CI [-0.0513, -0.0395]), masked 0.5255
    (-0.0325), worse in every unit group. Teacher gate had passed (0.846 vs 0.438). Implementer: teacher biased in
    the causally predictable part. constraints_ok false = node timing artefact (same graph as parent). SURPRISE
    (|move| > 0.010): reviewer audit + strategist debrief running; GPU 0 held until both return. KILLED.
    Delete cache/cons-d7-1/targets.npy (3 GB) after the debrief unless a control-variate follow-up needs it.
  - ts-e1-1 (e-1 BatchEnsemble K=4) scored ~14:30: 0.44013, +0.0003 vs cons-level-1 (CI [-0.0020, +0.0026]), masked
    0.5585 (+0.0005), 1.48x the parent's graph (~45.5 us/row projected on the 8470). Members diverse (rms 0.111) but
    each -0.0026 vs parent; averaging +0.0030 only buys back the sharing cost. KILLED (< +0.002). Shared-weight
    members do not deliver the seed-ensemble gain: with L-20 the deployable-variance route is closed.
  - d-7 DEBRIEF (strategist, ~14:45): the label-noise view is falsified in its strong form (teacher explains ~70% of
    weighted label variance = future move, irreducible causally); an exact control-variate d-7 nets ~0 (nuisance
    variance adds back what it removes; PPI needs extra unlabelled rows). Do not spend GPU on d-7 variants.
    Ranked next: (1) data-scaling probe, (2) full-data final fit (human), (3) online lagged recalibration, oracle gate first.
  - Dispatched ~14:50 (OVERRIDE of select_next, reason: the debrief's ranked diagnostics decide whether the 0.66 route
    is data (full fit) or nothing on this trunk; neither depends on the pending d-7 audit, so the surprise-rule order
    is relaxed): dscale-half-1 (GPU 0) / dscale-half-2 (GPU 1) = cons-level-1 recipe on disjoint chain halves, 12
    epochs (same steps). Read delta = parent - mean(half): >= 0.008 -> full-data retrain is the main route; < 0.004
    closes the data family. probe-lagcal (CPU) = oracle gate for lag-200 online affine recalibration (kill < +0.003).
  - probe-lagcal KILLED (~15:20): oracle lag-200 affine recal +0.063 (CV) but it is label carry-over within i0 price
    epochs (rows with no i0 price change in (s-200, s]: +0.427; others +0.004; >= 3 price events between: +0.012,
    >= 10: -0.004). A deployable pseudo-label cannot recover it. d-7 audit: no bug, teacher bias, L-21.
  - DATA SCALING (dscale-half-1/2, ~15:40): half the train chains, 12 epochs (same steps), exported epoch 6 (peak; val
    falls ~0.01 by epoch 12 = overfits): search 0.43060 / 0.43134 = -0.0092 [-0.0119, -0.0064] / -0.0085 [-0.0121,
    -0.0049] vs cons-level-1; masked 0.5520 / 0.5523 (-0.0059). So ~0.009 all-rows / ~0.006 masked per doubling
    (upper bound: mid-schedule export). Pre-registered rule (>= 0.008) -> data is the strongest measured lever.
    Implication: the full fit (train 9281 -> ~12.5k seqs, x1.34, log2 0.43) is worth ~+0.004 all-rows / ~+0.0025
    masked by size alone, matching the measured LB +0.0039 (full-xo-1f); vault-period rows may be worth more on LB.
    Expected LB of a full fit of the cons-level-1 recipe ~0.652-0.653: still < 0.66. Diagnostic runs, no review.
    Worktree wt/dscale-half-2 (detached, same commit 0ed5523) can be removed.
  - Ideation round 4 (~15:50, plateau): context notes/retrieval/2026-10-31-r4-context.md, brief
    notes/retrieval/2026-10-31-r4-brief.md (F1 data efficiency, F2 queue-imbalance ratio, F3 TreeNet/delta/QAT;
    adjacent field = LHC L1 trigger ML). Lenses a (HFT), b (signal/stats), e (LHC trigger), deny running.
    GPU 0 meanwhile: cons-crop-1 = brief F1.1 within-sequence random-offset crops on cons-level-1 (obvious direction,
    kill < +0.002 search or < +0.001 masked). Cross-sequence chain windows = legality unclear, ask human.
  - SESSION STOPPED ~16:00 BY THE HUMAN ("stopp for nå"). All agents stopped, no GPU process running.
    RESUME: (1) cons-crop-1: implementer was stopped mid-code (uncommitted edits in wt/cons-crop-1 src/data.py,
    src/train.py, never trained); re-dispatch with the same brief (it is in this file's entry above + brief F1.1),
    telling it to review/finish or discard the partial edits. (2) Round 4 lenses a/b/e/deny were stopped before
    returning: re-spawn all four (same inputs: r4-context + r4-brief), then novelty filter + selection. (3) Human
    questions open: cross-sequence chain windows (legality), full fit of cons-level-1 recipe (bin/train_full + LB),
    c-6, F1.2, D6, 8470 node for timing.
  - (old) SESSION STOPPED ~07:00 on the usage limit. RESUME: tuned-lr112-1 (GPU 0) and pp-e5-1 (CPU) implementers were
    still running; check runs/<id>/record.json + writeup.md, then bin/score each (alone), reviewer for the
    killed round-3 runs (cons-e2-1, pp-c9-1, pp-d8-1, con-deny13-1, cons-d6-1). If the 2x112 r64 member penalty
    is <= 0.0015: train its second seed, pack the pair, time it on an 8470 node, then ask the human for train_full.
    Next GPU idea: d-7 hindsight-teacher targets. Human questions still open: 2-GPU/8470 allocation, F1.2 mask
    diagnostic, c-6 domain-tag LB pair.
  - Strategic read: variance levers top out ~+0.004 masked; 0.66 needs ~+0.009 LB. The biggest untested lever is
    aligning training with the scored rows (D6: g-weighting; or is_scored-weighted valid rows in the final
    full-data fit). Re-asked to the human 2026-10-31.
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
- 2026-10-28 ~15:30 (human: run jobs without asking). ens-xo3-1 = packed mean of xo-gm1-sig4-1 + rev-xo-s0 +
  rev-xo-s1 (no training, python -m src.fast_innov, exp/speed-1 acdd9be): search 0.44246 (+0.0036 vs best seed, CI
  [+0.0015, +0.0055]; +0.0087 / +0.0046 vs s0 / s1), masked 0.5608 (+0.0042, masked/all > 1: transfers like wmse).
  NOT deployable: 140 us/row, 7757 s projected. Speed menu (runs/speed-1/menu.py, ORT core only, random weights):
  2x128 20.8, 2 cores 2x128 56.6, 3 cores 120.7, 2x160 29.5, 2x192 45.9, 2x256 114, 3x128 29.5, 2 cores 2x96 31.6,
  2x96 16.9 us/row. Cost jumps once weights pass ~1.3 MB (L2 = 2 MB/core here); the platform factor 1.3 was
  measured on <= 0.9 MB models, so large models carry extra platform risk.
- Dispatched ~15:55 (select_next: conservative mutation, plateau flag set, 6 since a significant gain): GPU 0
  cons-distill-1 = distil the 3-seed ensemble into one 2x128 student (target 0.5 y + 0.5 teacher, in-sample teacher on
  train; kill < +0.002 vs cons-ep6-1). GPU 1 tuned-h160-1 = hidden 160 (plateau fork, tuned_specialist; kill < +0.003
  vs cons-ep6-1 or > 45 us/row). Both from exp/speed-1 acdd9be, seed 2, 6 epochs.
- cons-distill-1 scored: search 0.43873 vs cons-ep6-1 0.43874, CI [-0.0009, +0.0009] -> KILLED (internal val +0.0017,
  shrinking each epoch; in-sample teacher suspected). Reviewer running. 31.8 us/row.
- Ideation round 2 running (plateau): brief notes/retrieval/2026-10-28-brief.md; lenses grandmaster, error
  analysis, adjacent field (BCI/speech), denial pass.
- Timing probes (runs/speed-1/menu2.py, ORT core only): low-rank input r=64 makes 2x160 23.6 us and 2x192 30.3 us
  (plain 29.5 / 45.9); int8 LSTM 2x256 43.5 (fp32 157) but depends on VNNI (ours has it; platform unknown);
  bidirectional packing of two 2x96 members 33.1 (no gain over 31.6 separate).
- CPU probe (runs/probe-affine/affine.py): per-unit-group affine recalibration, cross-fitted on halves of the 256
  internal-val seqs, HURTS every wmse model: cons-ep6-1 -0.0016, xo-gm1-sig4-1 -0.0011, rev-xo-s0 -0.0012,
  cons-gm1-1 -0.0015. wmse already calibrates per group; I-3's +0.003 was on mse references. Kills d-2 (its own CPU
  gate) and brief D2 / gm-5's group-affine part on the wmse trunk.
- Dispatched ~16:35: GPU 0 cons-ema-1 = EMA weights (d 0.998) on cons-ep6-1, same trajectory; kill < +0.0015.
  Scored: 0.43892, +0.00018 vs cons-ep6-1 (CI [+0.00001, +0.00035]) -> KILLED (OneCycle anneal already averages;
  EMA helps only at epochs 1-3 on internal val). Reviewer running.
- Ideation round 2 done: 20 ideas + 4 brief items in notes/ideas.jsonl (round 2). Killed at their own cheap probes:
  c-4 (heterogeneous innovation + raw pair: +0.001 vs +0.004 for a same-type seed pair, runs/probe-affine/pairs.py)
  and d-2 (group affine hurts). Selected: b-pair96 (deployable 2x96 seed pair), adj-5 (recurrent DropConnect),
  adj-3 (speckled input masking); b-h160 running. Parked/proposed: rest (see statuses).
- tuned-h160-1 scored: 0.43946, +0.0007 vs cons-ep6-1 (CI [-0.0014, +0.0028]), masked 0.5591 (+0.0025), 39.5 us/row
  -> KILLED (< +0.003): capacity does not bind. Training on GPU 1 ran ~4x slower per epoch (cause unknown; GPU 1 idle
  afterwards). cons-distill-1 reviewed accept_with_caveat (L-15: deploy members within budget, do not distil).
- GPU 1 now (~15:25): cons-wdrop-1 = adj-5 recurrent DropConnect p 0.25 + locked dropout 0.1, 8 epochs, vs xo-gm1-sig4-1.
- b-pair96 KILLED: pair96-s2 alone 0.43418 (-0.0046 vs cons-ep6-1, CI [-0.0069, -0.0024]) but masked 0.5559 (-0.0007);
  ens-pair96-1 (packed s2+s0, fast_innov 970f168) 0.43857 (-0.0002 vs cons-ep6-1), masked 0.5581 (+0.0015), 42.0 us/row.
  The pair only recovers the member penalty. Ensembling within the L2 budget on this CPU buys ~+0.0015 masked at most.
- cons-wdrop-1 (adj-5, recurrent DropConnect 0.25 + locked 0.1, 8 epochs) scored: 0.43918, +0.0004 vs xo-gm1-sig4-1
  (CI [-0.0014, +0.0020]), masked 0.5584 (+0.0018), 30.8 us/row. Val peak moved 5 -> 7 at the same level. KILLED.
  Pattern: h160, pair96 and wdrop each give +0.0015..+0.0025 masked, none resolvable alone.
- cons-futy-1 (brief D1 future-y aux heads) 0.43848, -0.0003 vs cons-ep6-1 (CI [-0.0016, +0.0011]), masked +0.0003:
  KILLED. cons-speckle-1 (adj-3) 0.43756, -0.0012 vs xo-gm1-sig4-1 (CI [-0.0034, +0.0010]), masked +0.0002: KILLED.
  Round 2 so far: 8 nulls (distill, EMA, h160, pair96, wdrop, speckle, futy, + c-4/d-2 CPU kills).
- Dispatched ~16:45: GPU 0 cons-level-1 (d-3 level-decoupled loss, lambda 0.5), GPU 1 cons-jlat-1 (d-1 joint
  lattice aux CE 0.3 for the 0.469/0.657 groups); both 6 epochs vs cons-ep6-1, judged on masked / 0.657 group.
- d-3 (level-decoupled loss): cons-level-1 (lambda 0.5, s2) +0.0011 (CI [-0.0005, +0.0026]), masked +0.0014;
  cons-level-2 (0.5, s0 vs cons-ep6-2) +0.0005, masked +0.0008; cons-level-3 (1.0, s2) +0.0006, masked +0.0021.
  Small, consistent, below kill line. d-1 cons-jlat-1 -0.0010: KILLED.
- Near-miss stack test ~17:40: xo-lvwd-1 (s2, GPU 0) and xo-lvwd-2 (s0, GPU 1) = level loss 1.0 + recurrent DropConnect
  0.25 + locked 0.1, 8 epochs (exp/xo-lvwd-1 430bc1c = cons-level-1 merged with cons-wdrop-1), vs xo-gm1-sig4-1 / rev-xo-s0.
  RESULT: xo-lvwd-1 0.43986 (+0.0011 vs xo, CI [-0.0014, +0.0036]), masked 0.5596 (+0.0030); xo-lvwd-2 0.43894
  (+0.0053 vs rev-xo-s0, CI [+0.0019, +0.0093], significant), masked 0.5584 (+0.0026). Seed gap 0.0009 (was 0.005).
  First consistent masked gain of round 2 (~+0.0028 on both seeds). Candidate new best: reviewer running with seed 1
  verification (GPU 0) and possibly an ablation (GPU 1).
- (done) GPU 1 (~16:10): cons-futy-1 = brief D1 future-y aux heads (h 25/50/100/200, lambda 0.5), 6 epochs vs cons-ep6-1.
- GPU 0 now (~15:55): cons-speckle-1 = adj-3 speckled input masking p 0.15 + column dropout, 8 epochs, vs xo-gm1-sig4-1.
- (done) GPU 0: pair96-s2 then pair96-s0 (gru_innov hidden 96, 6 epochs, config-only from acdd9be), then pack with
  python -m src.fast_innov into ens-pair96-1 and score (target: beat cons-ep6-1 by >= +0.003 masked at <= 45 us/row).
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
