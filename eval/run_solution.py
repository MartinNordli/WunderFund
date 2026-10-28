"""Run a submission's PredictionModel row by row, exactly like the platform callback loop.

Frozen evaluation code. Runs inside envs/infer.sif (the competition image) with no access to
labels. Mirrors utils.ScorerStepByStep: one PredictionModel instance, sequences in order,
DataPoint(seq_ix, step, need_prediction, state=float32 row view) for every row.

Usage:
  python eval/run_solution.py --submission DIR --split {search,vault} --data data/dev \
      --seqs 0,5,17 | --all  [--workers N] --out-preds P.npy --out-json J.json [--determinism]
Per-row timing is only meaningful with --workers 1 pinned to one CPU (bin/score does this).
"""
import argparse
import importlib.util
import json
import os
import resource
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np

SEQ_LEN, WARMUP = 20_000, 99
STARTER = Path(__file__).resolve().parents[1] / "starter"


def load_model_class(sub_dir):
    sys.path.insert(0, str(STARTER))  # platform provides utils.DataPoint
    sys.path.insert(0, str(sub_dir))
    spec = importlib.util.spec_from_file_location("solution", Path(sub_dir) / "solution.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PredictionModel


def run_seqs(args):
    sub_dir, X_path, ids_path, seq_rows = args
    PM = load_model_class(sub_dir)
    from utils import DataPoint  # importable once load_model_class has set sys.path
    X = np.load(X_path, mmap_mode="r")
    ids = np.load(ids_path)
    t0 = time.perf_counter()
    model = PM()
    init_s = time.perf_counter() - t0
    preds = np.zeros((len(seq_rows), SEQ_LEN, 2), dtype=np.float32)
    secs, errors = [], []
    for j, r in enumerate(seq_rows):
        # Real copy: ascontiguousarray on a contiguous memmap row is a view, so cold pages would be
        # read from disk inside the timed loop (approved fix, 2026-10-28).
        feats = np.array(X[r], dtype=np.float32, copy=True)
        seq = int(ids[r])
        t = time.perf_counter()
        for step in range(SEQ_LEN):
            need = step >= WARMUP
            out = model.predict(DataPoint(seq, step, need, feats[step]))
            if not need:
                if out is not None:
                    errors.append(f"seq {seq} step {step}: non-None during warm-up")
            else:
                v = np.asarray(out, dtype=np.float32)
                if v.shape != (2,) or not np.isfinite(v).all():
                    errors.append(f"seq {seq} step {step}: bad output {out!r}")
                    v = np.zeros(2, np.float32)
                preds[j, step] = v
        secs.append(time.perf_counter() - t)
        if len(errors) > 20:
            break
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return {"rows": list(map(int, seq_rows)), "preds": preds, "secs": secs, "init_s": init_s,
            "peak_rss_mb": rss_mb, "errors": errors[:20]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--split", required=True, choices=["search", "vault"])
    ap.add_argument("--data", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--seqs")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--determinism", action="store_true", help="rerun first sequence in a fresh model")
    ap.add_argument("--out-preds")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    X_path = str(Path(a.data) / f"{a.split}_X.npy")
    ids_path = str(Path(a.data) / f"{a.split}_ids.npy")
    n = len(np.load(ids_path))
    rows = np.arange(n) if a.all else np.array([int(s) for s in a.seqs.split(",")])
    chunks = [c.tolist() for c in np.array_split(rows, a.workers) if len(c)]
    tasks = [(a.submission, X_path, ids_path, c) for c in chunks]
    if a.workers == 1:
        results = [run_seqs(tasks[0])]
    else:
        with get_context("spawn").Pool(a.workers) as pool:
            results = pool.map(run_seqs, tasks)

    preds = np.concatenate([r["preds"] for r in results])
    secs = sum((r["secs"] for r in results), [])
    errors = sum((r["errors"] for r in results), [])
    report = {
        "split": a.split, "rows": rows.tolist(), "n_seqs": len(rows), "workers": a.workers,
        "sec_per_seq": secs, "us_per_row": 1e6 * float(np.sum(secs)) / (len(secs) * SEQ_LEN) if secs else None,
        "init_s": max(r["init_s"] for r in results),
        "peak_rss_mb": max(r["peak_rss_mb"] for r in results), "errors": errors,
    }
    if a.determinism:
        again = run_seqs((a.submission, X_path, ids_path, [int(rows[0])]))
        report["deterministic"] = bool(np.array_equal(again["preds"][0], preds[0]))
    if a.out_preds:
        np.save(a.out_preds, preds)
    Path(a.out_json).write_text(json.dumps(report))
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "sec_per_seq")}))


if __name__ == "__main__":
    main()
