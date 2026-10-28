#!/usr/bin/env python3
"""Arm, operator and parent selection for the research loop (docs/protocol.md section 6.1).

Stdlib only (runs inside the sandbox). Reads runs/*/record.json, prints one JSON decision and
appends it to runs/_dispatch_log.jsonl (unless --dry-run).

Rules implemented:
- reward = gain_norm = (score - parent_score) / noise_std (metric maximized, dir=+1). An experiment
  that broke a hard constraint or was rejected by the reviewer gets reward FAIL_REWARD.
- arm choice: UCB1 with c=1 on mean reward; with probability 0.3 a softmax sample over the means.
  Untried arms have infinite UCB (and mean 0 in the softmax).
- budget: over the last 10 dispatches, 70% exploit (conservative, tuned_specialist, ensemble) and 30%
  explore (aggressive_rewrite, robust_simple, contrarian). If the chosen arm would push the explore
  share of the last 10 outside [0.2, 0.4], the best-UCB arm of the other group is used instead.
- curriculum: ensemble only when >= 3 valid nodes from >= 3 different model families exist.
- parents: rank-based sampling, p_i ~ exp(-(rank_i / (N-1)) / 0.2), among the arm's valid nodes,
  else among all valid nodes.
- crossover with probability 0.15 when a second valid parent with a different model family or core
  technique set exists.
- flags: plateau (>= 5 completed experiments since the last significant improvement of the best) and
  surprise (latest |score - strongest parent| > SURPRISE_ABS = 0.010, i.e. ~3x the paired chain-level SE of a
  difference; human decision 2026-10-28, replacing |gain_norm| > 3, which fired at ~1 SE).
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXPLOIT = ["conservative", "tuned_specialist", "ensemble"]
EXPLORE = ["aggressive_rewrite", "robust_simple", "contrarian"]
ARMS = EXPLOIT + EXPLORE
C_UCB, P_SOFTMAX, EXPLORE_SHARE, SHARE_TOL, WINDOW = 1.0, 0.3, 0.3, 0.1, 10
TEMP_PARENT, P_CROSSOVER, FAIL_REWARD = 0.2, 0.15, -1.0
PLATEAU_N, SURPRISE_ABS = 5, 0.010


def load(runs):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_journal import load_records, is_valid
    recs = load_records(runs)
    return recs, is_valid


def reward(r, is_valid):
    if r.get("search_score") is None:
        return None  # not scored yet
    if r.get("constraints_ok") is False or r.get("reviewer_verdict") == "reject":
        return FAIL_REWARD
    return r.get("gain_norm")


def rank_sample(nodes, rng, temp=TEMP_PARENT):
    nodes = sorted(nodes, key=lambda r: -r["search_score"])
    n = len(nodes)
    w = [math.exp(-((i / (n - 1)) if n > 1 else 0) / temp) for i in range(n)]
    return rng.choices(nodes, weights=w, k=1)[0]


def techniques(r):
    return (r.get("model_family"), frozenset(r.get("core_techniques") or []))


def decide(recs, is_valid, rng):
    valid = [r for r in recs if is_valid(r)]
    dispatched = [r for r in recs if r.get("strategy_arm") in ARMS]
    stats = {a: [] for a in ARMS}
    for r in dispatched:
        rw = reward(r, is_valid)
        if rw is not None:
            stats[r["strategy_arm"]].append(rw)
    n_total = sum(len(v) for v in stats.values())
    families = {r.get("model_family") for r in valid}
    allowed = [a for a in ARMS if a != "ensemble" or (len(valid) >= 3 and len(families) >= 3)]

    def mean(a):
        return sum(stats[a]) / len(stats[a]) if stats[a] else 0.0

    def ucb(a):
        if not stats[a]:
            return float("inf")
        return mean(a) + C_UCB * math.sqrt(math.log(max(n_total, 1)) / len(stats[a]))

    table = {a: {"n": len(stats[a]), "mean_gain_norm": round(mean(a), 4),
                 "ucb": (round(ucb(a), 4) if ucb(a) != float("inf") else "inf")} for a in ARMS}
    if rng.random() < P_SOFTMAX:
        mode = "softmax"
        ws = [math.exp(mean(a)) for a in allowed]
        arm = rng.choices(allowed, weights=ws, k=1)[0]
    else:
        mode = "ucb1"
        best = max(ucb(a) for a in allowed)
        arm = rng.choice([a for a in allowed if ucb(a) == best])

    last = [r["strategy_arm"] for r in dispatched][-(WINDOW - 1):]
    override = None
    if last:
        share_if = (sum(a in EXPLORE for a in last) + (arm in EXPLORE)) / (len(last) + 1)
        if len(last) + 1 >= 3 and abs(share_if - EXPLORE_SHARE) > SHARE_TOL:
            group = EXPLORE if share_if < EXPLORE_SHARE else EXPLOIT
            cand = [a for a in group if a in allowed]
            if cand and arm not in group:
                best = max(ucb(a) for a in cand)
                override = f"budget: explore share would be {share_if:.2f}; switched from {arm}"
                arm = rng.choice([a for a in cand if ucb(a) == best])

    parents, operator = [], "mutation"
    if valid:
        pool = [r for r in valid if r.get("strategy_arm") == arm] or valid
        p1 = rank_sample(pool, rng)
        parents = [p1["id"]]
        if arm != "ensemble" and rng.random() < P_CROSSOVER:
            others = [r for r in valid if r["id"] != p1["id"] and techniques(r) != techniques(p1)]
            if others:
                parents.append(rank_sample(others, rng)["id"])
                operator = "crossover"

    # flags
    completed = [r for r in recs if r.get("search_score") is not None and r.get("strategy_arm") in ARMS]
    since = 0
    for r in reversed(completed):
        if r.get("significant") and is_valid(r):
            break
        since += 1
    latest = completed[-1] if completed else None
    # Move vs the strongest parent (gain_norm is the max over parents, which a crossover inflates).
    means = [c["mean"] for c in ((latest or {}).get("ci_vs_parent") or {}).values() if c]
    delta = (min(means) if means else latest["gain_norm"] * latest["noise_std"]
             if latest and latest.get("gain_norm") is not None and latest.get("noise_std") else None)
    flags = {"plateau": since >= PLATEAU_N, "experiments_since_significant_gain": since,
             "surprise": bool(delta is not None and abs(delta) > SURPRISE_ABS),
             "surprise_delta": delta,
             "surprise_run": latest["id"] if latest else None}
    best = max(valid, key=lambda r: r["search_score"]) if valid else None
    return {"arm": arm, "operator": operator, "parent_ids": parents, "mode": mode, "budget_override": override,
            "ensemble_allowed": "ensemble" in allowed, "arms": table,
            "explore_share_last": round(sum(a in EXPLORE for a in last) / len(last), 3) if last else None,
            "best": best and {"id": best["id"], "search_score": best["search_score"]}, "flags": flags,
            "n_valid": len(valid)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(REPO / "runs"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    seed = a.seed if a.seed is not None else int(time.time() * 1000) % 2**31
    recs, is_valid = load(a.runs)
    out = decide(recs, is_valid, random.Random(seed))
    out["rng_seed"] = seed
    out["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    print(json.dumps(out, indent=1))
    if not a.dry_run:
        with open(Path(a.runs) / "_dispatch_log.jsonl", "a") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
