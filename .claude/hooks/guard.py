#!/usr/bin/env python3
"""PreToolUse guard (docs/protocol.md section 8). Stdlib only; runs on the host.

- Nobody touches SECURE_DIR through any tool (the scorer reaches it via bin/score only).
- No git push / force / hard reset / clean, no recursive deletion of runs/ or notes/.
- Only the main session may run bin/score; nobody may run bin/unseal (the human does).
- Per-role write scopes for Edit/Write (agent_type from the hook input).
- The main session must confirm edits to frozen evaluation code and data (asks the human).
"""
import json
import os
import re
import sys

REPO = "/cluster/home/martnal/WunderFund"
SECURE = "/cluster/home/martnal/WunderFund_secure"

WRITE_SCOPES = {  # agent_type -> allowed path prefixes (relative to REPO) for Edit/Write
    "implementer": ["wt/", "runs/"],
    "explorer": ["notes/data_card.md", "notes/data_profile.json", "scripts/explore/"],
    "anomaly-hunter": ["notes/insights.md", "scripts/explore/"],
    "reviewer": ["notes/lessons.md", "runs/"],
    "strategist": [],
}
FROZEN = ["eval/metric.py", "eval/run_eval.py", "eval/run_solution.py", "eval/noise.json",
          "eval/search_mask.npy", "data/", "bin/", "envs/", "scripts/setup_data.py", ".claude/settings.json",
          ".claude/hooks/"]

DANGEROUS_BASH = [
    (r"\bgit\b[^|;&]*\bpush\b", "git push is denied"),
    (r"\bgit\b[^|;&]*(--force\b|\s-f\b|--force-with-lease)", "forced git operations are denied"),
    (r"\bgit\b[^|;&]*\breset\b[^|;&]*--hard", "git reset --hard is denied"),
    (r"\bgit\b[^|;&]*\bclean\b", "git clean is denied"),
    (r"\bgit\b[^|;&]*\bbranch\b[^|;&]*\s-D\b", "git branch -D is denied"),
    (r"\bgit\b[^|;&]*\bfilter-(branch|repo)\b", "history rewriting is denied"),
    (r"\bunseal\b", "unsealing vault scores is reserved for the human (checkpoint 5)"),
]
RM_PROTECTED = re.compile(r"(^|[\s/'\"])(runs|notes)(/[^\s/]*)?/?(['\"]|\s|$)")


def decide(decision, reason):
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                             "permissionDecision": decision,
                                             "permissionDecisionReason": reason}}))
    sys.exit(0)


def rel(path, cwd):
    p = os.path.realpath(os.path.join(cwd, os.path.expanduser(path)))
    return p, (p[len(REPO) + 1:] if p.startswith(REPO + "/") else None)


def main():
    ev = json.load(sys.stdin)
    tool = ev.get("tool_name", "")
    ti = ev.get("tool_input", {}) or {}
    agent = ev.get("agent_type")  # None in the main session
    cwd = ev.get("cwd") or REPO
    blob = json.dumps(ti)

    if "WunderFund_secure" in blob or os.path.realpath(SECURE) in blob:
        decide("deny", "SECURE_DIR is sealed; only bin/score reads it")

    if tool == "Bash":
        cmd = ti.get("command", "")
        for pat, why in DANGEROUS_BASH:
            if re.search(pat, cmd):
                decide("deny", why)
        if re.search(r"\b(rm|rmdir)\b", cmd) and re.search(r"\s-(\w*[rR]\w*)\b|--recursive", cmd):
            if RM_PROTECTED.search(cmd):
                decide("deny", "recursive deletion in runs/ or notes/ is denied")
        if re.search(r"\bfind\b.*\b(runs|notes)\b.*-delete", cmd):
            decide("deny", "deletion in runs/ or notes/ is denied")
        if "bin/score" in cmd and agent is not None:
            decide("deny", "only the orchestrator triggers scoring")
        return

    path = ti.get("file_path") or ti.get("notebook_path") or ti.get("path")
    if not path:
        return
    real, r = rel(path, cwd)
    if real.startswith(SECURE):
        decide("deny", "SECURE_DIR is sealed")
    if tool not in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        return
    if agent is None:
        if r and any(r == f or r.startswith(f) for f in FROZEN):
            decide("ask", f"{r} is frozen evaluation/data infrastructure; confirm this edit")
        return
    scopes = WRITE_SCOPES.get(agent)
    if scopes is None:
        return  # built-in agent types: governed by sandbox + permissions
    if not r or not any(r == s or r.startswith(s) for s in scopes):
        decide("deny", f"{agent} may only write to {scopes or 'nothing'}; got {r or real}")


if __name__ == "__main__":
    main()
