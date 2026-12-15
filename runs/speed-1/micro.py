import importlib.util, sys, time
import numpy as np
REPO = "/cluster/home/martnal/WunderFund"
sys.path.insert(0, REPO + "/starter")
from utils import DataPoint
spec = importlib.util.spec_from_file_location("s", REPO + "/runs/speed-1/sub_fast/solution.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
m = mod.PredictionModel()
X = np.array(np.load(REPO + "/data/dev/vault_X.npy", mmap_mode="r")[5], dtype=np.float32)
N = 20000
def tm(f):
    t = time.perf_counter(); f(); return 1e6 * (time.perf_counter() - t) / N
def ort_only():
    for i in range(N): m.run(m.io[i & 1])
def full():
    for i in range(N): m.predict(DataPoint(7, i, i >= 99, X[i]))
def front():
    xs, e, t = m.xs[0], m.e[0], m.t
    for i in range(N):
        np.copyto(xs, X[i]); np.multiply(xs, m.a, out=e); np.multiply(m.xs[1], m.b, out=t)
        np.subtract(e, t, out=e); np.subtract(e, m.d, out=e); np.maximum(e, m.lo, out=e); np.minimum(e, m.hi, out=e)
        np.not_equal(m.xe[0], m.xe[1], out=m.ne); np.logical_or.reduceat(m.ne, mod.GROUP_STARTS, out=m.rb)
        np.copyto(m.bits[0], m.rb)
def one_call():
    a = m.t
    for i in range(N): np.multiply(a, a, out=a)
for f in (full, ort_only, front, one_call, full, ort_only, front):
    print(f.__name__, round(tm(f), 2))
