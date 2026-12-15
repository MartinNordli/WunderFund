"""Interleaved A/B timing of two submissions' PredictionModel on the same rows, same process, pinned to
one CPU (infer image). usage: python ab.py SUB_A SUB_B [reps] [rows]"""
import importlib.util, os, sys, time
import numpy as np
sys.path.insert(0, "/cluster/home/martnal/WunderFund/starter")
from utils import DataPoint
cpus = sorted(os.sched_getaffinity(0)); os.sched_setaffinity(0, {cpus[-1]})
subs = sys.argv[1:3]; reps = int(sys.argv[3]) if len(sys.argv) > 3 else 5; N = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
X = np.load("/cluster/home/martnal/WunderFund/data/dev/search_X.npy", mmap_mode="r")
feats = np.array(X[0, :N], dtype=np.float32)
models = []
for i, s in enumerate(subs):
    sys.path.insert(0, s)
    spec = importlib.util.spec_from_file_location(f"sol{i}", os.path.join(s, "solution.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); sys.path.pop(0)
    models.append(m.PredictionModel())
res = [[] for _ in subs]
for r in range(reps):
    for i in (range(len(subs)) if r % 2 == 0 else reversed(range(len(subs)))):
        pm = models[i]; t = time.perf_counter()
        for step in range(N):
            pm.predict(DataPoint(r * 10 + i, step, step >= 99, feats[step]))
        res[i].append(1e6 * (time.perf_counter() - t) / N)
for s, v in zip(subs, res):
    print(f"{s}: median {np.median(v):.1f} us/row  reps {[round(x, 1) for x in v]}")
print(f"ratio B/A = {np.median(res[1]) / np.median(res[0]):.3f}; per-rep ratios {[round(b / a, 3) for a, b in zip(*res)]}")
