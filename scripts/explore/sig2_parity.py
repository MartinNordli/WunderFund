"""Parity: row-by-row submission preds (selfcheck --out-preds) vs batched GPU preds for the same seqs."""
import json
import sys

import numpy as np

run = "/cluster/home/martnal/WunderFund/runs/agg-sig2-1"
split, path = sys.argv[1], sys.argv[2]
rows = json.load(open(sys.argv[3]))["rows"]
a = np.load(path)
b = np.load(f"{run}/preds/{split}.npy", mmap_mode="r")[rows]
d = float(np.abs(a[:, 99:] - b[:, 99:]).max())
print(json.dumps({"split": split, "rows": rows, "parity_max_abs_diff": d}))
