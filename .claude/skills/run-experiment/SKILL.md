---
name: run-experiment
description: Orchestrator procedure for one research-loop iteration, steps 3-5 of docs/protocol.md section 6 (dispatch implementers in worktrees, score with the frozen scorer, review, update records). Use after scripts/select_next.py has chosen arm, operator and parents.
---
# Run one experiment (protocol section 6, steps 3-5)

Preconditions: notes/progress.md is current, and `python3 scripts/select_next.py` has produced a
decision (arm, operator, parent_ids, flags). If flags.surprise or flags.plateau is set, handle that first
(section 6: surprise means a reviewer audit plus a strategist debrief, and checkpoint 4 if the move is > 0.010;
plateau means forking the best under a different arm plus an ideation round).

## 1. Prepare (orchestrator, sandboxed Bash, each command on its own)
1. Pick the idea: the selected idea from notes/ideas.jsonl for the arm. For conservative or tuned_specialist,
   pick a targeted change backed by the latest ablation or lesson.
2. Choose the run id: `<arm-short>-<idea_id>-<n>`, lowercase, [a-z0-9_.-].
3. Read the parent's git_ref from runs/<parent>/record.json and create the worktree:
   `git worktree add wt/<id> -b exp/<id> <parent_git_ref>`
4. `mkdir -p runs/<id>` and copy the parent's config.json into it as a starting point.
5. GPU: one implementer per GPU (0 or 1). Never run more experiments than GPUs. Check notes/progress.md
   "Running".

## 2. Dispatch an implementer (Agent tool, subagent_type implementer)
The brief must contain: run id, worktree path, GPU, parent id(s) with git_ref and score, operator, arm,
the idea text (whole, never merged with other ideas), hypothesis, kill criterion, lesson ids to apply,
whether OOF is required, and the expected output (see .claude/agents/implementer.md). For a crossover,
name both parents and ask for one coherent solution. Record the dispatch under "Running" in
notes/progress.md.

## 3. Score (only the orchestrator; run the command alone)
`/cluster/home/martnal/WunderFund/bin/score <id>`
This packages the submission, runs the row-by-row parity, timing and determinism check in the
competition image, scores search, seals vault, and writes score.json and the scorer fields in record.json.
Never read or report vault numbers.

## 4. Review (Agent tool, subagent_type reviewer, never the implementer itself)
The brief contains: run id, parent(s), current best id and score, noise_std, and the GPU free for
verification runs if the run is a new best (significant=true). Score any verification runs the reviewer
creates. If the move vs the strongest parent exceeds 0.010 (flags.surprise), this is a surprise: stop at checkpoint 4 after the audit.

## 5. Update state
- `python3 scripts/build_journal.py --top 10`
- notes/ideas.jsonl: set the idea's status (tested/won/killed) and experiment_ids.
- notes/progress.md: Current best, Running, Next, Open questions, Last checkpoint.
- If it is a new best: re-invoke anomaly-hunter for error analysis, and consider an LB submission
  (keep >= 3 of the 5 daily submissions in reserve, and log it in notes/submissions.md).
- Commit: `git add runs/<id>/{config.json,record.json,writeup.md,score.json,train_meta.json,review.md} runs/<id>/submission notes`
  then `git commit -m "<id>: <one line>"`. Never push.
