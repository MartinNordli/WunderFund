"""Throwaway: dummy search/vault labels (random, with NaN blocks) + a view check. Deleted after the smoke test."""
import os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from src.data import full_train_view, load_split

lab = os.environ["WF_LABELS"]
rng = np.random.default_rng(0)
for split in ("search", "vault"):
    n = len(load_split(split)["ids"])
    y = np.lib.format.open_memmap(f"{lab}/{split}_y.npy", mode="w+", dtype=np.float32, shape=(n, 20000, 2))
    for i in range(0, n, 64):
        b = rng.standard_normal((min(64, n - i), 20000, 2)).astype(np.float32) * 0.5
        b[..., 0] += (np.arange(i, i + len(b)) % 7)[:, None] * 0.01  # per-seq tag
        if split == "vault":
            b[:, 5000:6000] = np.nan
        y[i:i + len(b)] = b
    if split == "search":
        y[0] = np.nan  # a sequence with no targets at all
    y.flush(); del y
X, Y = full_train_view(["search", "vault"])
print("view", X.shape, Y.shape, X.offsets)
tr = load_split("train")
for g in (0, 9545, int(X.offsets[1]), int(X.offsets[1]) + 7, int(X.offsets[2]) + 1872):
    k = int(X.split_of(g)); name = X.names[k]; loc = g - X.offsets[k]
    ref_x = (tr["X"] if name == "train" else load_split(name)["X"])[loc, :50]
    ref_y = (tr["y"][loc, :50] if name == "train" else np.load(f"{lab}/{name}_y.npy", mmap_mode="r")[loc, :50])
    assert np.array_equal(X[np.array([g]), :50][0], ref_x)
    assert np.array_equal(Y[np.array([g]), :50][0], ref_y, equal_nan=True)
print("view matches per-split arrays: OK")
