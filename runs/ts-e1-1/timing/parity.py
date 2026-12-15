"""Parity: row-by-row ONNX preds (run_solution --out-preds) vs batched GPU preds/search.npy for the same rows."""
import json, sys
import numpy as np
rows = json.load(open(sys.argv[2]))["rows"]
a = np.load(sys.argv[1])
b = np.load("/cluster/home/martnal/WunderFund/runs/ts-e1-1/preds/search.npy", mmap_mode="r")[rows]
d = np.abs(a[:, 99:] - b[:, 99:])
print(json.dumps({"rows": rows, "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean())}))
