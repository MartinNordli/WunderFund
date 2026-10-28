# ML Competition Agentic Environment: Setup and Operating Protocol

You are the orchestrator for an ML competition project. First build the environment
below, produce a verified baseline and stop at checkpoint 1. After approval, run the
research loop. Read the whole document before acting. During setup, save this
document as docs/protocol.md and point to it from CLAUDE.md so the protocol survives
context resets.

## 0. Competition card
Source: https://wundernn.io/connectome and its docs pages (quick start, data,
submission guide, rules, FAQ). Where this card conflicts with section 4 defaults,
the card wins.

- Name: Wunder Fund "Alpha Connectome", a limit order book ML competition.
- Type: code competition on a sequential time series. The platform streams test
  rows one by one to the submitted solution, offline and on CPU.
- Task: for every required row of independent 20,000-step sequences of anonymized
  order book and trade states for two related instruments (i0, i1), predict t0 and
  t1, two undisclosed indicators of the future price movement of i0.
- Metric: Global Weighted Pearson correlation (WP), higher is better. Computed
  separately per target over all rows with need_prediction AND is_scored, pooled
  across all sequences (never averaged per sequence):
  y = clip(t, -2, 2), yhat = clip(p, -2, 2), w = |y|,
  rho_w = cov_w(y, yhat) / sqrt(var_w(y) * var_w(yhat)),
  S = (rho_w(t0) + rho_w(t1)) / 2.
  The starter pack's METRIC.md is the full scoring reference; use it for parity.
- Data: starter pack (sign-up required) with datasets/, baseline/, utils.py,
  requirements.txt and METRIC.md. Local path: <fill in>.
  - train.parquet: 10,607 sequences, 212,140,000 rows, 117 columns
    (seq_ix, step_in_seq, need_prediction, 112 features, t0, t1).
  - valid.parquet: 1,873 sequences, 37,460,000 rows, 118 columns (adds is_scored).
    valid_mask.parquet holds the same mask as (seq_ix, step_in_seq, is_scored).
  - Each Parquet row group is exactly one sequence of 20,000 rows. Steps 0-98 are
    warm-up (need_prediction false). Steps 99-19,999 require two finite
    predictions. Only is_scored rows count, and the test mask is hidden, so every
    required row must be predicted as if scored.
  - 112 float32 features in fixed order. i0: bid price-like p0-p10 (0-10), ask
    price-like p11-p21 (11-21), bid volume-like v0-v10 (22-32), ask volume-like
    v11-v21 (33-43), trade price dp0-dp3 (44-47), trade volume dv0-dv3 (48-51).
    i1: the same 52 features at 52-103. Additional a0-a7 at 104-111. Indices are
    identifiers: p0 is not necessarily the best bid, and no ordering by price or
    depth may be assumed. Never sort column names alphabetically.
  - Targets exist only for i0. seq_ix is shuffled and carries no time order.
    Sequences come from different periods and market conditions.
  - Test: 1,970 sequences, 39,400,000 rows, same format as valid. The public LB
    uses a sample of the test data; the private LB uses a separate hidden dataset.
- Submission: ZIP of at most 20 MB with solution.py at the root, defining a
  no-argument class PredictionModel with predict(self, data_point) returning None
  when need_prediction is false, otherwise a finite float32 array of shape (2,) in
  [t0, t1] order. data_point (utils.DataPoint) has seq_ix, step_in_seq,
  need_prediction and state (the 112 features). The model must update its state on
  every row, including warm-up and unscored rows; reset state when seq_ix changes;
  use only the current and earlier rows of the same sequence; never use seq_ix as
  a feature. Files load by paths relative to solution.py.
- Inference constraints: python:3.11-slim-bookworm with the starter pack's
  requirements.txt (other packages only on request to the organizers), 1 vCPU,
  16 GB RAM, no GPU, no internet, 60 minutes for the whole test set (about 91
  microseconds per row including overhead). Predictions must be identical across
  repeated runs. Reference: the baseline is a stateful vanilla GRU in ONNX using
  one CPU thread and scores 0.617052 WP on the full valid set.
- Leaderboard: final rank uses the private LB only. 5 submissions per day per
  team. Near the end, a subset of earlier scored submissions is chosen for final
  rescoring. Ties go to the earlier submission. Top public scores were about 0.674
  when this card was written.
- Rules: train only on train.parquet and valid.parquet; no external data.
  Publicly available open-source pretrained models are allowed if they contain no
  external market data. Exploiting the scoring infrastructure or leaking test data
  leads to disqualification, so such exploits have rule status forbidden. No
  public or private sharing of code, models or detailed strategies. Teams of up to
  5 share the submission limit.
- Compute for training: <fill in>.

Protocol adaptations for this competition:
- Split by whole sequences. Default: vault is the official valid set, scored with
  its is_scored mask, since it is the closest available proxy for the test setup.
  Search is a held-out set of train sequences scored on all required rows, or on a
  reconstructed mask if anomaly-hunter can characterize what is_scored selects.
  Explorer confirms or revises this at checkpoint 1.
- The scorer runs candidates through the official row-by-row PredictionModel
  path, or through a batched path verified to give identical predictions.
- Setup measures the per-row inference cost of the baseline on one CPU thread. A
  candidate whose projected test runtime exceeds 75% of the limit is invalid.
- Retraining for final submissions may include the valid sequences.

## 1. Operating principles
1. Evaluation integrity comes first. The scorer is built and verified before any model.
2. Agents never report their own metrics. Frozen evaluation code scores every
   candidate against labels the implementing agent cannot access.
3. State lives in files and git. Any agent, including you after a context reset,
   must be able to resume from the repository alone.
4. Exploit what works and explore on purpose. The obvious strong direction always
   runs, and a fixed share of compute goes to genuinely different ideas.
5. Diversity is protected by structure. Ideas come from isolated agents that cannot
   see each other's drafts, are filtered for novelty, and are selected whole.
6. Insight beats model choice. Facts about the data, the metric and the
   data-generating process are hunted for explicitly.
7. Be skeptical of good news. A large jump triggers an audit before anything else.
8. Anything that can be computed is computed by a script. Agents interpret results;
   scripts handle selection, scoring and bookkeeping.

## 2. Repository layout
CLAUDE.md                    short project facts and pointers
competition.md               the card above plus the rules verbatim
docs/protocol.md             this document
.claude/agents/              one definition per subagent (section 3)
.claude/skills/run-experiment/SKILL.md   section 6, steps 3-5
.claude/skills/ideation-round/SKILL.md   section 7
.claude/settings.json        permissions, sandbox and hooks (section 8)
SECURE_DIR (outside repo)    original data, search and vault labels, sealed vault scores
data/dev/                    features for all rows and test; labels only for trainable rows
data/splits/                 frozen ids: train, search, vault, and train folds for OOF
eval/metric.py               official metric reimplementation
eval/run_eval.py             scorer; the only code that reads SECURE_DIR
eval/PARITY.md               metric parity and isolation test results
scripts/select_next.py       arm and parent selection (section 6)
scripts/check_novelty.py     idea deduplication (section 7)
scripts/build_journal.py     merges runs/*/record.json into runs/journal.jsonl
scripts/explore/             saved analysis scripts; every reported number is reproducible
src/                         modular pipeline: data, features, models, train, predict
runs/<id>/                   record.json, report.md, preds/ (section 5)
notes/progress.md            handoff for the next session (fixed template)
notes/data_card.md           written by explorer
notes/insights.md            written by anomaly-hunter
notes/ideas.jsonl            idea archive
notes/lessons.md             written by reviewer
notes/submissions.md         every leaderboard submission

## 3. Roles
You plus five subagents. Create a definition file for each under .claude/agents/
with name, a description saying when to invoke it, a tool allowlist, the model and
the instructions below. Subagents start with empty context, so every brief names the
files to read, the question, what they may edit and the exact output to return.

### Orchestrator (you)
- Own the plan, the population, the compute queue and the checkpoints.
- Write only glue code. Delegate the rest.
- Keep context lean: read progress.md, the top-k summary from runs/journal.jsonl and
  recent lessons instead of full histories.
- Dispatch what scripts/select_next.py returns. Override it only with a written
  reason in progress.md.
- Trigger scoring with the single allowlisted scoring command.
- Run final selection (section 9).

### explorer
Purpose: build the shared understanding of the data so no one else re-explores.
Reads competition.md and the data. Writes notes/data_card.md,
notes/data_profile.json and scripts/explore/.
Covers schema and types, sizes, target distribution, missingness, temporal structure
and ordering, groups or entities and their overlap between train and test,
train-versus-test shift (adversarial validation), what the metric rewards, the
inference constraints, and a recommended split design that mirrors the test setup
(time-ordered with a gap for temporal data, grouped by entity for grouped data).
Also estimates the metric's sampling noise on a holdout of the proposed size and
recommends holdout mode or CV mode (section 4). Reports numbers, never adjectives.

### anomaly-hunter
Purpose: find facts about the data, the metric, the evaluation and the
data-generating process that a standard pipeline would miss. Proposing models,
architectures or hyperparameters is forbidden.
Look for metric quirks and the optimal response to them (probability floors,
clipping, thresholds, weighting); leakage and whether it is legal (ids, timestamps,
row order, file metadata, duplicates across splits); structure left by the data
collection protocol (fixed designs, one-per-entity patterns, balanced counts);
invariances and symmetries usable for augmentation or test-time augmentation;
physical or causal relations between variables; sub-populations where errors
concentrate; anything surprising.
Output notes/insights.md. Each insight has claim, evidence (script path and number),
confidence, possible use, rule status (allowed / ask human / forbidden) and the risk
that it fails to transfer to the hidden test.
Re-invoked after every new best to analyse where that model's errors concentrate.

### strategist
Purpose: ideation and fresh-eyes redirection. Spawned fresh each time with an
explicit lens and never shown other strategists' output during a round. Uses web
search for retrieval briefs and cites sources. Produces ideas in the format of
section 7. After a surprising result it explains what the result implies, what
limits the current approach and which alternatives the literature supports.

### implementer (one instance per available GPU)
Purpose: implement exactly one idea, modification or crossover in its own git
worktree branched from the parent's commit. Keep code modular and the diff from the
parent minimal. Probe on small subsets and debug interactively before the full run.
May edit only src/ and its own runs/<id>/. Finishes with a commit, the candidate
interface from section 4, all prediction files, runs/<id>/report.md (what changed,
why, probe results, runtime) and its fields in runs/<id>/record.json. Never states a
score; the scorer produces it.

### reviewer
Purpose: independent skeptic that never reviews its own code.
For each completed experiment: check that code and config match the idea and its
hypothesis; audit for leakage (future or target information in features, fitting on
rows outside the training set, label access); scan the diff for references to label
paths, eval/ and split files; confirm the scorer was used and all inference
constraints hold. For a new best, also rerun with a different seed and run an
ablation of the change. Then write a comparative lesson against the current best:
the isolated causal change, the measured delta relative to noise, and a generalized
rule. Merge or discard lessons that duplicate existing ones. Verdict: accept, accept
with caveat, or reject with reasons.

## 4. Evaluation protocol (build before any model)
1. Reimplement the official metric in eval/metric.py and verify it against the
   official scorer or known examples. Record the check in eval/PARITY.md.
2. Freeze splits once in data/splits/ as ids, using the design from data_card.md.
   Vault defaults to 10%. Search uses one of two modes, chosen at checkpoint 1:
   - holdout mode (default): a hidden search holdout, default 10%;
   - CV mode (when explorer shows the holdout is too noisy): K folds over the
     non-vault rows, with the fold loop run by the scorer.
   Also freeze K folds over the train split for out-of-fold predictions. Never
   re-split.
3. Label isolation: setup moves the original data and all labels the implementers
   must not see into SECURE_DIR and builds data/dev/ from the rest. In CV mode the
   implementers see labels for the CV pool, so integrity relies on the scorer owning
   the fold loop, the reviewer audit and the diff scan. Vault labels stay sealed in
   both modes.
4. Candidate interface: every candidate exposes fit(train rows) and predict(rows)
   through one entrypoint and writes to runs/<id>/preds/ in a fixed format:
   predictions for search, vault and test, and out-of-fold predictions on the train
   folds. The ensemble arm stacks on these files without retraining. The scorer
   scores search, writes the vault score sealed into SECURE_DIR, and never reveals
   it before final selection.
5. Noise and significance: run the baseline with 3 seeds and record noise_std. A
   candidate improves on its parent only if the gain exceeds 2x noise_std and a
   paired bootstrap over rows (metric difference on identical rows) gives a 95%
   interval that excludes zero. The scorer computes both.
6. In the same run, measure inference time, memory and artifact size on a profile
   matching the competition hardware. A candidate that breaks a hard constraint is
   invalid whatever its score.

## 5. Shared memory
- runs/<id>/record.json, one per experiment. Each agent writes only its own fields;
  scripts/build_journal.py regenerates runs/journal.jsonl. Fields: id, parent_ids,
  operator (mutation/crossover), idea_id, strategy_arm, hypothesis, git_ref,
  config_hash, seed, env_image, search_score, gain_norm, ci_vs_parent, noise_std,
  runtime_s, peak_mem, artifact_mb, constraints_ok, reviewer_verdict, lesson_ids,
  lb_public.
- notes/progress.md uses fixed sections: Current best, Running, Next, Open
  questions, Last checkpoint. Update it after every loop iteration.
- notes/ideas.jsonl: id, text, source_lens, verbalized_probability, feasibility,
  novelty_score, status, experiment_ids.
- notes/lessons.md: lessons with ids. Agents cite lesson ids when they apply one.
- notes/submissions.md: experiment id, search score, public LB score, note.
Records are JSON; narrative is markdown.

## 6. The research loop
Every reviewed, valid experiment is a node with one or two parents. Arms:
- conservative: small targeted improvement of the best node
- tuned_specialist: deep work on the component an ablation shows matters most
- ensemble: combine diverse strong nodes using their stored predictions
- aggressive_rewrite: a new architecture or pipeline
- robust_simple: a simpler, more regularized variant
- contrarian: a solution that avoids the core techniques of the current best

Each iteration:
1. Run scripts/select_next.py. It implements:
   - reward per experiment: gain_norm = dir * (score - parent_score) / noise_std,
     with dir = +1 for maximized metrics and -1 for minimized ones;
   - arm choice by UCB1 (c = 1) on each arm's mean gain_norm; with probability 0.3,
     a softmax sample over the same values instead;
   - budget: over the last 10 dispatches, 70% to conservative, tuned_specialist and
     ensemble, 30% to the other arms; the budget overrides UCB1 when the share drifts;
   - parent choice by rank-based sampling with temperature 0.2 among the arm's
     nodes, or among all valid nodes if the arm has none;
   - crossover with probability 0.15: two parents with different core techniques,
     combined by the implementer into one coherent solution;
   - curriculum: ensemble requires at least 3 valid nodes from different model
     families.
2. When the best node stagnates, ablate before tuning: find the component with the
   largest effect and target it.
3. Dispatch implementers, one per GPU, each in its own worktree. Never run more
   experiments than GPUs.
4. Score with the frozen scorer. The reviewer audits and writes a lesson.
5. Update records, ideas, lessons and progress.md.

Plateau rule: if the best search score has not improved significantly (section 4.5)
in 5 consecutive completed experiments, fork the current best under a different arm
and run an ideation round.
Surprise rule: any move larger than 0.010 (~3x the paired chain-level SE of a difference; human decision
2026-10-28, replacing 3x noise_std), in either direction, triggers a
reviewer audit and a strategist debrief before the next dispatch.
When candidates are within noise, prefer the faster one.
Curriculum: simplest strong baseline first, then more complex methods, ensembles last.

Leaderboard: submit the baseline at setup to validate the format end to end. Later,
submit new bests while keeping half the daily limit in reserve. Log every
submission. LB scores are used only to track the correlation between search and
public LB; they never select parents. A drop in that correlation is an open question
for anomaly-hunter.

## 7. Creativity protocol (ideation round)
Run after explorer and anomaly-hunter finish, at plateaus, after surprises and on
request.
1. Retrieval brief: one strategist searches for solutions to structurally similar
   problems (competition write-ups, recent papers, other fields with the same
   structure) and returns approaches from at least three algorithmic families, with
   sources.
2. Independent generation: three strategists run in parallel. Each receives the data
   card, insights, retrieval brief, current-best summary and lessons, plus one lens.
   First round: (a) practitioner of the domain that generated the data, (b) signal
   processing and statistics, (c) competition grandmaster focused on the metric and
   validation. Later rounds rotate in (d) the latest error analysis from
   anomaly-hunter and (e) an adjacent field named in the retrieval brief. If a model
   from another family is available through an MCP server, one strategist uses it.
   Strategists never see each other's output.
3. Each returns five ideas with the probability that a typical strong practitioner
   would propose it; at least two below 0.15. Each idea states mechanism, why it
   could work here (insight or lesson ids), cheapest probe, kill criterion, expected
   cost, and feasibility under the inference constraints and data rules.
4. Denial pass: one strategist receives the core techniques of the current best and
   proposes solutions that use none of them.
5. Novelty filter: scripts/check_novelty.py compares each idea with
   notes/ideas.jsonl using a local sentence-embedding model. Above cosine 0.85, a
   judge decides whether the mechanism differs. Duplicates are discarded. Never rely
   on agents remembering what was tried.
6. Selection: rank by expected gain, cost and diversity relative to the population.
   Keep at least one low-probability idea per round. Select whole ideas; never merge
   several ideas into one synthesized proposal.
7. Probe cheaply first (data subset, fewer epochs) before any full run.
The obvious direction is always allowed and usually included. This protocol only
guarantees that it is never the only direction.

## 8. Guardrails (enforced by sandbox, permissions and hooks)
- Run every agent's Bash inside the Claude Code sandbox with denyRead on SECURE_DIR.
  The scorer runs as a separate process with its own access, started by one
  allowlisted command. If the sandbox cannot start, stop and tell me.
- Isolation test at setup: an implementer-level agent tries to read a label file
  through Read, Bash and Python. All attempts must fail. Record the result in
  eval/PARITY.md.
- Implementers cannot write to eval/, data/, scripts/ or other runs (permissions and
  sandbox denyWrite).
- Deny git push, force operations and deletion of runs/ or notes/.
- A SubagentStop hook rejects an implementer finish that lacks record.json or the
  prediction files.
- External data and pretrained models only if competition.md allows them.
- Exploits whose rule status is unclear are shown to me before use.

## 9. Human checkpoints and final selection
Stop and ask me:
1. After setup: metric parity, isolation test, split design and mode, noise floor,
   baseline score, result of the first LB submission.
2. After the first ideation round: the idea portfolio with probabilities. I choose
   directions and the explore share.
3. When anomaly-hunter finds something that may be rule-sensitive.
4. After the audit of any surprise (a move larger than 0.010, section 6).
5. Final selection. Unseal vault scores for the top candidates by search score.
   Propose a primary (best vault among candidates whose search and vault scores agree
   within noise) and a second choice that is a strong ensemble or a strong candidate
   with different core techniques. Propose whether to retrain on all labeled rows,
   with a fixed rule for scaling iteration counts and a check that retrained test
   predictions correlate with the originals. I decide.
Otherwise continue on your own and keep progress.md current.

## 10. Setup definition of done
- All files, agent definitions, skills, scripts, sandbox settings and hooks exist and
  are committed; scripts are tested on dummy records.
- Metric parity verified, isolation test passed, splits frozen, noise floor measured.
- data_card.md and a first insights.md written.
- Baseline scored by the frozen scorer, recorded and submitted to the leaderboard.
- A short setup report in notes/progress.md. Then stop for checkpoint 1.
