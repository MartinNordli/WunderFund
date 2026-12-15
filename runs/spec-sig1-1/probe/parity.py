import sys, numpy as np
d = sys.argv[1]
o = np.load(sys.argv[2] if len(sys.argv) > 2 else f"{d}/onnx_preds.npy"); p = np.load(f"{d}/preds/search.npy", mmap_mode="r")[:len(o)]
print("max_abs_diff", float(np.abs(o[:, 99:] - p[:, 99:]).max()), "pred std", o[:, 99:].std(axis=(0, 1)), "mean", o[:, 99:].mean(axis=(0, 1)))
e = np.load(f"{d}/preds/search_ep.npy", mmap_mode="r")
print("ep shape", e.shape, e.dtype, "corr f*/ep t0", np.corrcoef(p[:, 99:, 0].ravel(), e[:len(o), 99:, 0].ravel())[0, 1])
