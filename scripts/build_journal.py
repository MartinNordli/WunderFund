#!/usr/bin/env python3
"""Merge runs/*/record.json into runs/journal.jsonl (sorted by creation) and print a top-k summary.

Stdlib only (runs inside the sandbox).  Usage: python3 scripts/build_journal.py [--top 10] [--runs DIR]
"""
import argparse
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# Search scores are only comparable within one split; records without the field predate split_v2.
CURRENT_SPLIT = json.loads((REPO / "data" / "dev" / "meta.json").read_text())["split_version"]


def load_records(runs_dir):
    recs = []
    for f in sorted(Path(runs_dir).glob("*/record.json")):
        try:
            r = json.loads(f.read_text())
        except json.JSONDecodeError as e:
            print(f"WARNING: {f}: {e}")
            continue
        r.setdefault("id", f.parent.name)
        cfg = f.parent / "config.json"
        r.setdefault("created_at", os.path.getmtime(cfg if cfg.exists() else f))
        recs.append(r)
    recs.sort(key=lambda r: (r["created_at"], r["id"]))
    return recs


def is_valid(r):
    return (r.get("search_score") is not None and r.get("constraints_ok") is True
            and r.get("reviewer_verdict") in ("accept", "accept_with_caveat")
            and r.get("split_version", 1) == CURRENT_SPLIT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(REPO / "runs"))
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    recs = load_records(a.runs)
    with open(Path(a.runs) / "journal.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    scored = sorted([r for r in recs if r.get("search_score") is not None], key=lambda r: -r["search_score"])
    print(f"{len(recs)} records, {len(scored)} scored, {sum(map(is_valid, recs))} valid")
    print(f"{'id':32} {'arm':18} {'search':>8} {'gain_n':>7} {'sig':>4} {'ok':>3} {'verdict':>18} {'rt_s':>6}")
    for r in scored[: a.top]:
        g = r.get("gain_norm")
        print(f"{r['id'][:32]:32} {str(r.get('strategy_arm'))[:18]:18} {r['search_score']:8.5f} "
              f"{(f'{g:7.2f}' if g is not None else '      -')} {('y' if r.get('significant') else '-'):>4} "
              f"{('y' if r.get('constraints_ok') else 'n'):>3} {str(r.get('reviewer_verdict'))[:18]:>18} "
              f"{(r.get('runtime_s') or 0):6.0f}")


if __name__ == "__main__":
    main()
