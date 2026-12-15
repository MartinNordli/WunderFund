"""Interleaved per-sequence timing of several submissions on vault seqs + denormal check."""
import importlib.util, json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
REPO = "/cluster/home/martnal/WunderFund"
sys.path.insert(0, REPO + "/starter")
from utils import DataPoint

def load(sub):
    spec = importlib.util.spec_from_file_location("sol_" + sub.replace("-", "_"), f"{REPO}/runs/{sub}/submission/solution.py")
    m = importlib.util.module_from_spec(spec); sys.path.insert(0, f"{REPO}/runs/{sub}/submission")
    spec.loader.exec_module(m); sys.path.pop(0)
    return m.PredictionModel()

subs = sys.argv[1].split(",")
split = sys.argv[2]; nseq = int(sys.argv[3])
X = np.load(f"{REPO}/data/dev/{split}_X.npy", mmap_mode="r")
ids = np.load(f"{REPO}/data/dev/{split}_ids.npy")
rows = np.linspace(0, len(ids) - 1, nseq).astype(int)
models = {s: load(s) for s in subs}
TINY = np.finfo(np.float32).tiny
res = {s: {"sec": [], "denorm_state": 0, "denorm_in": 0, "checked": 0} for s in subs}
for k, r in enumerate(rows):
    feats = np.array(X[r], dtype=np.float32, copy=True)
    seq = int(ids[r])
    order = subs if k % 2 == 0 else subs[::-1]
    for s in order:
        m = models[s]; t = time.perf_counter()
        for step in range(20000):
            m.predict(DataPoint(seq, step, step >= 99, feats[step]))
        res[s]["sec"].append(time.perf_counter() - t)
    # denormal scan on a separate pass (untimed), every 50th row
    for s in subs:
        m = models[s]; m.seq_ix = None
        for step in range(20000):
            m.predict(DataPoint(seq, step, step >= 99, feats[step]))
            if step % 50 == 0:
                res[s]["checked"] += 1
                for st in m.states:
                    a = np.abs(st); res[s]["denorm_state"] += int(((a > 0) & (a < TINY)).sum())
                a = np.abs(getattr(m, "inp", np.zeros(1, np.float32))); res[s]["denorm_in"] += int(((a > 0) & (a < TINY)).sum())
    print(k, seq, {s: round(res[s]["sec"][-1], 3) for s in subs}, flush=True)
out = {s: {"us_per_row_mean": 1e6 * np.mean(v["sec"]) / 20000, "us_per_row_max": 1e6 * np.max(v["sec"]) / 20000,
           "sec": v["sec"], "denorm_state": v["denorm_state"], "denorm_in": v["denorm_in"], "checked": v["checked"]} for s, v in res.items()}
out["rows"] = rows.tolist()
json.dump(out, open(f"{REPO}/runs/diag-timeout/timing_{split}.json", "w"))
print(json.dumps({s: {k: v for k, v in o.items() if k != "sec"} for s, o in out.items() if s != "rows"}, indent=1))
