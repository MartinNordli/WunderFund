"""Which i0 price columns carry the spread-like (common) part of the targets?

ksum = k0 + k1 (targets in units). For every i0 price column (and every bid x ask pair), map its exact
value to the mean ksum on 160 fit sequences and report out-of-sample R^2 on 80 other sequences
(unseen values -> global mean). Exact-value lookups of continuous columns would overfit, hence the
held-out R^2. Outputs runs/explore/spread_columns.json.
"""
import json, os
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/explore")
names = json.load(open(f"{D}/meta.json"))["features"]
X = np.load(f"{D}/train_X.npy", mmap_mode="r"); Y = np.load(f"{D}/train_y.npy", mmap_mode="r")
units = np.load(f"{OUT}/train_units.npy")
rng = np.random.default_rng(5)
idx = np.sort(rng.choice(X.shape[0], 240, replace=False))
S = np.arange(99, 20000, 5)
x = np.stack([np.asarray(X[i])[S][:, :52] for i in idx])
y = np.stack([np.asarray(Y[i])[S] for i in idx]).astype(np.float64)
k = np.round(y / units[idx][:, None, None])
ksum = k[:, :, 0] + k[:, :, 1]
tr, te = slice(0, 160), slice(160, 240)


def oos_r2(keys_tr, keys_te, t_tr, t_te):
    allk = np.concatenate([keys_tr, keys_te])
    _, inv = np.unique(allk, return_inverse=True)
    itr, ite = inv[:len(keys_tr)], inv[len(keys_tr):]
    n = inv.max() + 1
    cnt = np.bincount(itr, minlength=n); s = np.bincount(itr, weights=t_tr, minlength=n)
    m = np.where(cnt > 0, s / np.maximum(cnt, 1), t_tr.mean())
    p = m[ite]
    return float(1 - np.mean((t_te - p) ** 2) / np.var(t_te)), float(np.mean(cnt[ite] > 0))


res = {"target": "ksum=k0+k1", "single": {}, "pairs_top": {}}
ttr, tte = ksum[tr].ravel(), ksum[te].ravel()
for j in list(range(0, 22)) + list(range(44, 48)):
    r2, cov = oos_r2(x[tr][:, :, j].ravel(), x[te][:, :, j].ravel(), ttr, tte)
    res["single"][names[j]] = {"oos_r2": r2, "coverage": cov}
pairs = {}
for b in range(0, 11):
    for a in range(11, 22):
        ktr = x[tr][:, :, b].ravel().astype(np.float64) * 1000 + x[tr][:, :, a].ravel()
        kte = x[te][:, :, b].ravel().astype(np.float64) * 1000 + x[te][:, :, a].ravel()
        pairs[f"{names[b]}+{names[a]}"] = oos_r2(ktr, kte, ttr, tte)[0]
res["pairs_top"] = dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:10])
res["single"] = dict(sorted(res["single"].items(), key=lambda kv: -kv[1]["oos_r2"]))
# per-column: within-seq correlation of column value with ksum (sign tells direction)
res["within_seq_corr_with_ksum"] = {}
for j in list(range(0, 22)):
    xv = x[:, :, j] - x[:, :, j].mean(1, keepdims=True); tv = ksum - ksum.mean(1, keepdims=True)
    res["within_seq_corr_with_ksum"][names[j]] = float((xv * tv).sum() / np.sqrt((xv ** 2).sum() * (tv ** 2).sum()))
json.dump(res, open(f"{OUT}/spread_columns.json", "w"), indent=1)
print(json.dumps(res, indent=1))
