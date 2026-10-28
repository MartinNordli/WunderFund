"""Time memmap reads and thin_batch on random 32-seq train batches, as the BatchLoader does (CPU)."""
import time

import numpy as np

from src.data import load_split, thin_batch

tr = load_split("train")
rng = np.random.default_rng(123)
for _ in range(4):
    b = np.sort(rng.choice(len(tr["X"]), 32, replace=False))
    t = time.time()
    X = np.ascontiguousarray(tr["X"][b])
    y = np.ascontiguousarray(tr["y"][b])
    t1 = time.time()
    out = thin_batch(X, y, rng)
    print("read %.2fs thin %.2fs" % (t1 - t, time.time() - t1), out[0].shape)
