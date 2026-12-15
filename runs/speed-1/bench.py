"""Interleaved per-sequence timing of submission dirs on one split + max abs pred diff vs the first.
Usage: python bench.py split nseq dir1,dir2,...   ('noop' = loop + DataPoint overhead only)"""
import importlib.util, json, sys, time
import numpy as np
REPO = "/cluster/home/martnal/WunderFund"
sys.path.insert(0, REPO + "/starter")
from utils import DataPoint

class Noop:
    def predict(self, dp):
        return None if not dp.need_prediction else np.zeros(2, np.float32)

def load(d):
    if d == "noop":
        return Noop()
    spec = importlib.util.spec_from_file_location("sol_%d" % abs(hash(d)), f"{d}/solution.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.PredictionModel()

split, nseq, dirs = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
X = np.load(f"{REPO}/data/dev/{split}_X.npy", mmap_mode="r")
ids = np.load(f"{REPO}/data/dev/{split}_ids.npy")
rows = np.linspace(0, len(ids) - 1, nseq).astype(int)
models = {d: load(d) for d in dirs}
sec = {d: [] for d in dirs}
diff = {d: 0.0 for d in dirs}
for k, r in enumerate(rows):
    feats = np.array(X[r], dtype=np.float32, copy=True)
    seq = int(ids[r])
    out = {}
    for d in (dirs if k % 2 == 0 else dirs[::-1]):
        m = models[d]
        pr = np.zeros((20000, 2), np.float32)
        t = time.perf_counter()
        for step in range(20000):
            v = m.predict(DataPoint(seq, step, step >= 99, feats[step]))
            if v is not None:
                pr[step] = v
        sec[d].append(time.perf_counter() - t)
        out[d] = pr
    for d in dirs:
        diff[d] = max(diff[d], float(np.abs(out[d][99:] - out[dirs[0]][99:]).max()))
    print(k, seq, {d.split("/")[-1] or d: round(sec[d][-1], 3) for d in dirs}, flush=True)
for d in dirs:
    print(f"{d}: {1e6 * np.mean(sec[d]) / 20000:.2f} us/row (max seq {1e6 * np.max(sec[d]) / 20000:.2f}), max|diff| vs first {diff[d]:.2e}")
