"""How much sequence-level information do temporally adjacent sequences share? (pairs from 18_adjacency.py)

For matched train->train pairs (A ends where B starts): correlation of per-sequence |y|-weighted target
mean, target std and zero share between A and B, vs random pairs of the same unit group. Also: share of
search sequences that have a matched train neighbour (either direction).
Outputs $WF_RUN_DIR/adjacent_levels.json.
"""
import json, os
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
REPO = os.environ.get("WF_REPO", ".")
pairs = np.load(f"{OUT}/adjacency_pairs.npy")
n_tr, n_se = 9546, 1061
good = pairs[:, 2] == 1
src, dst = pairs[good, 0], pairs[good, 1]
is_tr = lambda j: j < n_tr
is_se = lambda j: (j >= n_tr) & (j < n_tr + n_se)
res = {}
se_with_tr = set(dst[is_se(dst) & is_tr(src)]) | set(src[is_se(src) & is_tr(dst)])
res["share_search_seqs_with_matched_train_neighbour"] = len(se_with_tr) / n_se
m = is_tr(src) & is_tr(dst)
a, b = src[m], dst[m]
Y = np.load(f"{D}/train_y.npy", mmap_mode="r")
units = np.round(np.load(f"{REPO}/runs/explore/train_units.npy"), 5)
need = np.unique(np.r_[a, b])
rng = np.random.default_rng(19)
stat = {}
for i in need:
    y = np.clip(np.asarray(Y[i, 99::4, 0], dtype=np.float64), -2, 2); w = np.abs(y)
    stat[i] = ((w * y).sum() / w.sum(), y.std(), (y == 0).mean())
A = np.array([stat[i] for i in a]); B = np.array([stat[i] for i in b])
# random partner with the same unit group, drawn from the same pool
pool = np.array(sorted(stat)); pu = units[pool]
rb = np.array([rng.choice(pool[pu == units[i]]) for i in a]); RB = np.array([stat[i] for i in rb])
for k, nm in enumerate(["wmean_t0", "std_t0", "zero_share_t0"]):
    res[f"corr_{nm}_adjacent"] = float(np.corrcoef(A[:, k], B[:, k])[0, 1])
    res[f"corr_{nm}_random_same_unit"] = float(np.corrcoef(A[:, k], RB[:, k])[0, 1])
res["n_pairs"] = int(len(a))
json.dump(res, open(f"{OUT}/adjacent_levels.json", "w"), indent=1)
print(json.dumps(res, indent=1))
