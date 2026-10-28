# Wunder Fund "Alpha Connectome": agentic ML competition project

**Operating protocol: docs/protocol.md. Read it before acting; it survives context resets.**
Competition card + organizer rules verbatim: competition.md. Resume state: notes/progress.md.
Deadline: 2026-11-15 23:59 UTC (final submission). 5 LB submissions/day.

## Facts
- Task: stream 20,000-row sequences (112 float32 features), predict t0, t1 of instrument i0 on steps
  99-19,999. Metric: global |y|-weighted Pearson on clipped [-2, 2] targets, mean over t0/t1.
- Inference: python 3.11, numpy 2.2.6 / onnxruntime 1.23.2 / pyarrow 19.0.1, 1 CPU, 16 GB, 60 min for
  39.4M rows, ZIP <= 20 MB, deterministic. Budget rule: projected platform runtime <= 2700 s. The
  platform is ~1.3x slower than this node (scorer uses 1.4, L-14), so the budget is ~49 us/row here (hard failure ~65).
- Official GRU baseline (starter/baseline): 0.617052 on valid with mask, 33.8 us/row here.

## Layout and isolation
- SECURE_DIR (outside the repo; its path is in bin/score) holds the raw data, search/vault labels, the
  vault mask and sealed vault scores. It is denied to every tool and to sandboxed Bash (the guard hook
  blocks any tool input that names it); only bin/score reads it.
- data/dev/: memmaps [seq, step, ...]: train_X/train_y/train_folds (9546 seqs), search_X (1061),
  vault_X (1873), *_ids.npy, meta.json. data/splits/split_v1.json is frozen. Never re-split.
- Splits: vault = official valid (scored with official is_scored mask). Search = 10% random train seqs,
  scored on all required rows. Train = the rest, with 5 OOF folds.
- Envs are apptainer images (inode quota is nearly full: ~44k files left. Never create venvs or many
  small files): envs/train.sif (torch 2.7.1 cu128) and envs/infer.sif (mirror of the scoring image).

## Commands (absolute paths; run each ALONE: chaining, redirects or `cd &&` keep it sandboxed and it fails)
- Run code (GPU 0|1|none, image train|infer), output teed to runs/<id>/logs/stdout.log:
  `/cluster/home/martnal/WunderFund/bin/launch <run_id> <gpu> <image> <cmd...>`
- Score (orchestrator only): `/cluster/home/martnal/WunderFund/bin/score <run_id>`.
  Noise floor: `bin/score --set-noise id1 id2 id3`
- Pipeline: `python -m src.main {probe|fit|predict|export|oof|all} --config runs/<id>/config.json`
- Loop: `python3 scripts/select_next.py`, `python3 scripts/build_journal.py --top 10`
- Novelty: `bin/launch tools none train python scripts/check_novelty.py --new notes/ideas_incoming.jsonl`
- Experiment worktree (orchestrator): `git worktree add wt/<id> -b exp/<id> <parent_git_ref>`
- Sandboxed Bash has no numpy/GPU/network: all Python with deps goes through bin/launch.
- Skills: .claude/skills/run-experiment (loop steps 3-5), .claude/skills/ideation-round (section 7).

## Deviations from the protocol defaults (approved or pending at checkpoint 1)
- Paired bootstrap resamples whole chains of adjacent sequences (split_v2 search_chain; D2, 2026-10-25),
  not rows or single sequences: both are autocorrelated, and the chain SE is ~2.2x the sequence SE.
  Scorer diagnostics (not selection criteria): search_by_unit, search_vault_mix, search_se_seq.
- "Test" predictions do not exist locally (the test set is hidden). The deployable artifact is
  runs/<id>/submission/ (+ submission.zip built by the scorer).
- OOF predictions (preds/oof.npy) are produced lazily (`src.main oof`), only before a node enters the
  ensemble arm, to save GPU time.
- Parity tolerance between the batched GPU preds and the row-by-row ONNX path: max abs diff 2e-3
  (observed 1e-5 with fp32 prediction).
