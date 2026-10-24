#!/usr/bin/env python3
"""SubagentStop hook: an implementer may only finish with a complete candidate (protocol 8).

The implementer's final message must contain a line `RUN_ID: <id>` (and `STATUS: FAILED` when
the attempt failed; then only record.json and report.md are required).
"""
import json
import re
import sys
from pathlib import Path

REPO = Path("/cluster/home/martnal/WunderFund")
REC_FIELDS = ("id", "parent_ids", "operator", "strategy_arm", "hypothesis", "git_ref", "config_hash",
              "seed", "env_image", "model_family", "core_techniques")


def block(reason):
    print(json.dumps({"decision": "block", "reason": reason}))
    sys.exit(0)


def main():
    ev = json.load(sys.stdin)
    if ev.get("agent_type") != "implementer":
        return
    msg = ev.get("last_assistant_message") or ""
    m = re.search(r"RUN_ID:\s*([a-z0-9][a-z0-9_.-]{0,63})", msg)
    if not m:
        block("Finish with a line `RUN_ID: <id>` (plus `STATUS: FAILED` if the attempt failed).")
    run = REPO / "runs" / m.group(1)
    failed = bool(re.search(r"STATUS:\s*FAILED", msg))
    need = ["record.json", "report.md"]
    if not failed:
        need += ["config.json", "preds/search.npy", "preds/vault.npy", "submission/solution.py"]
        try:
            cfg = json.loads((run / "config.json").read_text())
            if cfg.get("oof"):
                need.append("preds/oof.npy")
        except Exception:
            pass
    missing = [f for f in need if not (run / f).is_file()]
    if missing:
        block(f"runs/{m.group(1)} is missing {missing}. Produce them before finishing.")
    try:
        rec = json.loads((run / "record.json").read_text())
    except Exception as e:
        block(f"record.json is not valid JSON: {e}")
    absent = [k for k in REC_FIELDS if k not in rec]
    if absent:
        block(f"record.json lacks implementer fields {absent}.")


if __name__ == "__main__":
    main()
