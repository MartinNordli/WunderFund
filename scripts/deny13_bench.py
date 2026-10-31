"""deny-13: per-row cost of the unoptimised numpy CacheRow reference on 2 vault seqs (1 thread)."""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.getcwd())
import numpy as np  # noqa: E402

from src.solution_epcache import CacheRow  # noqa: E402

X = np.load(os.path.join(os.environ["WF_DATA"], "vault_X.npy"), mmap_mode="r")
d = np.load(os.path.join(os.environ["WF_RUN_DIR"], "cache", "decoder.npz"))
c = CacheRow(d["w"], float(d["b"]))
tot, n = 0.0, 0
for r in (0, 1):
    x = np.array(X[r], np.float32)
    t = time.perf_counter()
    for s in range(len(x)):
        c.step(x[s], s == 0)
    tot += time.perf_counter() - t
    n += len(x)
print(f"CacheRow us/row {1e6 * tot / n:.1f} (Xeon 6248R, unoptimised reference)", flush=True)
