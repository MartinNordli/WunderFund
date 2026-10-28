"""Compare row-by-row submission predictions (run_solution --out-preds) with the batched GPU preds.
usage: python scripts/hft2_parity.py <rowbyrow_preds.npy> <split> <comma rows> <run_dir>"""
import json
import sys

import numpy as np

rb = np.load(sys.argv[1])
split, rows, run_dir = sys.argv[2], [int(r) for r in sys.argv[3].split(",")], sys.argv[4]
P = np.load(f"{run_dir}/preds/{split}.npy", mmap_mode="r")
d = float(np.abs(rb[:, 99:] - P[rows, 99:]).max())
res = {"split": split, "rows": rows, "max_abs_diff": d}
print(json.dumps(res))
json.dump(res, open(f"{run_dir}/logs/parity_{split}.json", "w"))
