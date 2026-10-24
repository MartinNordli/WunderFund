#!/usr/bin/env python3
"""SubagentStop hook: an implementer may only finish with a complete candidate (protocol 8).

The implementer's final message must contain a line `RUN_ID: <id>` (and `STATUS: FAILED` when
the attempt failed; then only record.json and writeup.md are required).
"""
import json
import re
import sys
from pathlib import Path

REPO = Path("/cluster/home/martnal/WunderFund")
REC_FIELDS = ("id", "parent_ids", "operator", "strategy_arm", "hypothesis", "git_ref", "config_hash",
              "seed", "env_image", "model_family", "core_techniques")


def block(reason):
    # Exit code 2 + stderr is the blocking form honoured for SubagentStop here (JSON on stdout was ignored).
    print(json.dumps({"decision": "block", "reason": reason}))
    print(reason, file=sys.stderr)
    sys.exit(2)


def last_text(ev):
    """Final assistant text: from the event if present, else from the subagent transcript."""
    if ev.get("last_assistant_message"):
        return ev["last_assistant_message"]
    path = ev.get("agent_transcript_path")
    text = ""
    try:
        for line in open(path):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            msg = rec.get("message") or {}
            if rec.get("type") == "assistant" or msg.get("role") == "assistant":
                content = msg.get("content")
                if isinstance(content, str):
                    parts = [content]
                else:
                    parts = [c.get("text", "") for c in content or [] if isinstance(c, dict) and c.get("type") == "text"]
                    parts += [json.dumps(c.get("input", "")) for c in content or []
                              if isinstance(c, dict) and c.get("type") == "tool_use" and "Handback" in c.get("name", "")]
                if any(p.strip() for p in parts):
                    text = "\n".join(parts)
    except (OSError, TypeError):
        pass
    return text


def main():
    ev = json.load(sys.stdin)
    with open(REPO / "runs" / "_hook_events.jsonl", "a") as f:  # diagnostics: which fields arrive
        f.write(json.dumps({k: (v if k != "last_assistant_message" else (v or "")[-300:])
                            for k, v in ev.items() if k not in ("transcript_path",)}) + "\n")
    if ev.get("agent_type") != "implementer":
        return
    msg = last_text(ev)
    m = re.search(r"RUN_ID:\s*([a-z0-9][a-z0-9_.-]{0,63})", msg)
    if not m:
        block("Finish with a line `RUN_ID: <id>` (plus `STATUS: FAILED` if the attempt failed).")
    run = REPO / "runs" / m.group(1)
    failed = bool(re.search(r"STATUS:\s*FAILED", msg))
    need = ["record.json", "writeup.md"]  # not report.md: the harness blocks subagents writing files named report*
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
