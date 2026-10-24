"""Idea deduplication with a local sentence-embedding model (docs/protocol.md section 7.5).

Run through the launcher (needs sentence-transformers; model cached in cache/hf, no network):
  /cluster/home/martnal/WunderFund/bin/launch tools none train \
      python scripts/check_novelty.py --new notes/ideas_incoming.jsonl [--archive notes/ideas.jsonl]
Each line of --new is a JSON idea with at least "id" and "text" (mechanism included in text).
Prints one JSON line per new idea: max cosine vs archive and vs earlier new ideas, nearest id,
novelty_score = 1 - max_cos, and needs_judge = max_cos > 0.85 (a judge then decides whether the
mechanism differs; duplicates are discarded).
"""
import argparse
import json
from pathlib import Path

import numpy as np

THRESHOLD = 0.85
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def read_jsonl(p):
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--archive", default="notes/ideas.jsonl")
    a = ap.parse_args()
    new, arch = read_jsonl(a.new), read_jsonl(a.archive)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL, device="cpu")
    enc = lambda xs: model.encode([x["text"] for x in xs], normalize_embeddings=True) if xs else np.zeros((0, 384))
    E_new, E_arch = enc(new), enc(arch)
    for i, idea in enumerate(new):
        sims = [(float(E_new[i] @ E_arch[j]), arch[j]["id"]) for j in range(len(arch))]
        sims += [(float(E_new[i] @ E_new[j]), new[j]["id"]) for j in range(i)]
        mx, nid = max(sims) if sims else (0.0, None)
        print(json.dumps({"id": idea["id"], "max_cos": round(mx, 4), "nearest": nid,
                          "novelty_score": round(1 - mx, 4), "needs_judge": mx > THRESHOLD}))


if __name__ == "__main__":
    main()
