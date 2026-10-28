"""Interleaved A/B timing of two submissions' full predict loops in one process (infer image).
usage: python scripts/hft2_ab_timing.py <subA> <subB> [seq_rows comma list] [reps]"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/cluster/home/martnal/WunderFund/starter")


def load(sub, name):
    spec = importlib.util.spec_from_file_location(name, Path(sub) / "solution.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PredictionModel


class DP:
    def __init__(self, s, t, x):
        self.seq_ix, self.step_in_seq, self.need_prediction, self.state = s, t, t >= 99, x


subs = sys.argv[1:3]
rows = [int(r) for r in (sys.argv[3] if len(sys.argv) > 3 else "0,1").split(",")]
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 2
split = sys.argv[5] if len(sys.argv) > 5 else "search"
PMs = [load(s, f"sol{i}") for i, s in enumerate(subs)]
XX = np.load(f"/cluster/home/martnal/WunderFund/data/dev/{split}_X.npy", mmap_mode="r")
res = {0: [], 1: []}
onnx = {0: [], 1: []}
for rep in range(reps):
    for r in rows:
        X = np.ascontiguousarray(XX[r])
        dps = [DP(r, t, X[t]) for t in range(len(X))]
        for i in (0, 1) if rep % 2 == 0 else (1, 0):
            pm = PMs[i]()
            t0 = time.perf_counter()
            for d in dps:
                pm.predict(d)
            res[i].append((time.perf_counter() - t0) / len(X) * 1e6)
            feed = {"features": pm.inp}
            feed.update(zip(pm.state_names, pm.states))
            t0 = time.perf_counter()
            for _ in range(5000):
                pm.session.run(None, feed)
            onnx[i].append((time.perf_counter() - t0) / 5000 * 1e6)
for i in (0, 1):
    print(subs[i], "predict us/row mean %.2f" % np.mean(res[i]), np.round(res[i], 1), "onnx %.2f" % np.mean(onnx[i]))
