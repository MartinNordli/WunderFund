---
name: ideation-round
description: Orchestrator procedure for a creativity/ideation round (docs/protocol.md section 7) - retrieval brief, isolated strategist lenses, denial pass, novelty filter, whole-idea selection. Use after explorer and anomaly-hunter finish, at plateaus, after surprises, or on request.
---
# Ideation round (protocol section 7)

Inputs every strategist gets (file paths in the brief, nothing pasted from other strategists):
competition.md, notes/data_card.md, notes/insights.md, notes/lessons.md, a current-best summary (id,
search score, noise_std, core techniques, runtime), and after step 1 the retrieval brief file.

1. Retrieval brief: spawn one strategist in retrieval mode. Save its output verbatim to
   notes/retrieval/<date>-brief.md. It must cover >= 3 algorithmic families, with sources.
2. Independent generation: spawn three strategists in parallel in ONE message, each with exactly one lens.
   - First round: (a) practitioner of the domain that generated the data (HFT / market microstructure),
     (b) signal processing and statistics, (c) competition grandmaster focused on the metric and validation.
   - Later rounds rotate in (d) the latest anomaly-hunter error analysis and (e) an adjacent field named in
     the retrieval brief.
   - If a model from another family is available through an MCP server, one lens uses it.
   - Never pass one strategist's output to another within a round.
3. Each returns five ideas in the JSON-lines format from .claude/agents/strategist.md, with at least two
   at verbalized_probability < 0.15.
4. Denial pass: one more strategist gets the core techniques of the current best (from its record.json) and
   proposes five ideas that use none of them.
5. Novelty filter: write all new ideas to notes/ideas_incoming.jsonl, then run (alone)
   `/cluster/home/martnal/WunderFund/bin/launch tools none train python scripts/check_novelty.py --new notes/ideas_incoming.jsonl`
   For needs_judge=true (cos > 0.85), spawn a fresh strategist as judge with both idea texts. It answers
   only "same mechanism" or "different mechanism" with one sentence. Discard duplicates.
6. Selection: rank by expected gain, cost and diversity relative to the population (model families and
   core techniques already in runs/journal.jsonl). Keep at least one low-probability idea (< 0.15). Select
   whole ideas and never merge them. Append every surviving idea to notes/ideas.jsonl with
   status "proposed" or "selected" and its novelty_score.
7. Each selected idea is probed cheaply first (data subset, few epochs) before a full run.
8. After the first round, stop at checkpoint 2: present the portfolio with probabilities, costs and the
   proposed explore share. The human chooses.
