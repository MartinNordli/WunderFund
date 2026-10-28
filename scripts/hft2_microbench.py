"""Micro-benchmarks for the hft-2 front-end choices (infer image, 1 thread)."""
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402


def bench(fn, n=20000):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1e6


rng = np.random.default_rng(0)
buf = rng.normal(size=225).astype(np.float32)
for h1, h2 in ((128, 64), (96, 48), (64, 32), (48, 24), (32, 16)):
    W1 = rng.normal(size=(h1, 225)).astype(np.float32) * 0.05
    W2 = rng.normal(size=(h2, h1 + 1)).astype(np.float32) * 0.05
    W3 = rng.normal(size=(14, h2 + 1)).astype(np.float32) * 0.05
    R = rng.normal(size=(4, 14)).astype(np.float32)
    a1 = np.ones(h1 + 1, np.float32); a2 = np.ones(h2 + 1, np.float32)
    v1, v2 = a1[:-1], a2[:-1]
    o = np.zeros(14, np.float32); r = np.zeros(4, np.float32); cap = np.float32(80)

    def dec():
        np.matmul(W1, buf, out=v1); np.maximum(v1, 0, out=v1)
        np.matmul(W2, a1, out=v2); np.maximum(v2, 0, out=v2)
        np.matmul(W3, a2, out=o); np.minimum(o, cap, out=o); np.exp(o, out=o)
        a, b, c, d = np.matmul(R, o, out=r).tolist()
        return 0.5 * a / b, c / d
    print(f"decoder {h1}/{h2}: {bench(dec):.2f} us", flush=True)
f = np.zeros(13, np.float32)
lst = [0.1] * 11


def set_items():
    for j in range(11):
        f[j] = lst[j]


def set_slice():
    f[:11] = lst


print(f"11 numpy setitems {bench(set_items):.2f} us, one slice from list {bench(set_slice):.2f} us")
x = rng.normal(size=112).astype(np.float32)
print(f"matmul 1 call {bench(lambda: np.matmul(W1, buf, out=v1)):.2f} us, maximum {bench(lambda: np.maximum(v1, 0, out=v1)):.2f} us")
