"""Micro-benchmark of the hft-2 solution front-end components (infer image, 1 thread).
usage: python scripts/hft2_timing.py <submission_dir> [seq_row]"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sub = Path(sys.argv[1])
row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sys.path.insert(0, "/cluster/home/martnal/WunderFund/starter")
spec = importlib.util.spec_from_file_location("solution", sub / "solution.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
X = np.ascontiguousarray(np.load("/cluster/home/martnal/WunderFund/data/dev/search_X.npy", mmap_mode="r")[row])
pm = mod.PredictionModel()
T = len(X)
ev0 = np.r_[False, np.any(X[1:, 0:22] != X[:-1, 0:22], 1)]
ev1 = np.r_[False, np.any(X[1:, 52:74] != X[:-1, 52:74], 1)]
print("event rates i0 %.3f i1 %.3f either %.3f" % (ev0.mean(), ev1.mean(), (ev0 | ev1).mean()))


class DP:
    def __init__(self, s, t, x):
        self.seq_ix, self.step_in_seq, self.need_prediction, self.state = s, t, t >= 99, x


dps = [DP(0, t, X[t]) for t in range(T)]
t0 = time.perf_counter()
for d in dps:
    pm.predict(d)
full = (time.perf_counter() - t0) / T * 1e6
print("full predict us/row %.2f" % full)

feed = {"features": pm.inp}
feed.update(zip(pm.state_names, pm.states))
t0 = time.perf_counter()
for i in range(20000):
    out = pm.session.run(None, feed)
print("onnx run us %.2f" % ((time.perf_counter() - t0) / 20000 * 1e6))
if not hasattr(pm, "dec"):
    sys.exit(0)
# components
buf = pm.buf
buf[:112] = X[100]; buf[112:224] = X[99]
n = 20000
t0 = time.perf_counter()
for _ in range(n):
    r = pm.dec(0, buf)
    m0 = 0.5 * float(r[0]) / float(r[1]); s0 = float(r[2]) / float(r[3])
print("decoder call us %.2f" % ((time.perf_counter() - t0) / n * 1e6))
eng = pm.engine
eng.reset()
t0 = time.perf_counter()
for i in range(n):
    eng.step_event(True, 0.3, 0.1, i % 3 == 0, 0.2)
print("engine step_event us %.2f" % ((time.perf_counter() - t0) / n * 1e6))
v = pm.v; nb = pm.nb
f = eng.f
t0 = time.perf_counter()
for i in range(n):
    v[nb:nb + 11] = f[:11]
print("copy f us %.2f" % ((time.perf_counter() - t0) / n * 1e6))
x = X[100]
t0 = time.perf_counter()
for i in range(n):
    zt = float(np.dot(pm.zw, x)) + float(pm.zb)
    v[nb + 11] = zt
    v[nb + 12] = eng.beta * zt
    eng.zprev = zt
print("per-row zt/micro us %.2f" % ((time.perf_counter() - t0) / n * 1e6))
feed = {"features": pm.inp}
feed.update(zip(pm.state_names, pm.states))
t0 = time.perf_counter()
for i in range(n):
    out = pm.session.run(None, feed)
print("onnx run us %.2f" % ((time.perf_counter() - t0) / n * 1e6))
