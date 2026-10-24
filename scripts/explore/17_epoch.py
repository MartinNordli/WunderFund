"""Book-price epochs: t0/t1 only change at steps where the i0 price vector changes (12_cost.py: 99.997%).

On the 10_refpreds.py set-A rows (train fold 0, labels + lgb_w/ridge_w reference predictions):
 - share of i0 price changes that change t0, t1, either;
 - WP of the reference predictor by causal position in the epoch (steps since the last i0 price change)
   and by non-causal position (steps until the next change; epoch length) -- the latter only as
   hypotheses for what is_scored might select;
 - share of reference-prediction variance that is within-epoch (where the target is constant).
Outputs $WF_RUN_DIR/epoch.json.
"""
import json, os, time
import numpy as np

OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
R = f"{OUT}/ref"
t_ = time.time()
meta = json.load(open(f"{R}/meta.json")); L = meta["L"]
SM = np.load(f"{R}/seqmeta.npy"); nS = len(SM)
keepA = SM[:, 3] == 0
Y = np.load(f"{R}/y.npy").astype(np.float64).reshape(nS, L, 2)[keepA]
AT = np.load(f"{R}/attr.npy").reshape(nS, L, -1)[keepA]
P = {k: np.load(f"{R}/{k}.npy").astype(np.float64).reshape(nS, L, 2)[keepA] for k in ("lgb_w", "ridge_w")}
n = Y.shape[0]
pch = AT[:, :, 0].astype(bool)
pch[:, 0] = True  # epoch boundary at the first required row
eid = np.cumsum(pch, 1)
age = np.zeros((n, L), np.int64); tonext = np.zeros((n, L), np.int64); elen = np.zeros((n, L), np.int64)
for s in range(n):
    e = eid[s]
    starts = np.r_[0, np.where(np.diff(e) != 0)[0] + 1]
    lens = np.diff(np.r_[starts, L])
    pos = np.arange(L) - np.repeat(starts, lens)
    age[s] = pos; elen[s] = np.repeat(lens, lens); tonext[s] = elen[s] - pos - 1
res = {}
c0 = np.r_[False] if False else None
ch0 = np.zeros((n, L), bool); ch0[:, 1:] = Y[:, 1:, 0] != Y[:, :-1, 0]
ch1 = np.zeros((n, L), bool); ch1[:, 1:] = Y[:, 1:, 1] != Y[:, :-1, 1]
pc = AT[:, 1:, 0].astype(bool)
res["share_price_changes_that_change_t0"] = float(ch0[:, 1:][pc].mean())
res["share_price_changes_that_change_t1"] = float(ch1[:, 1:][pc].mean())
res["share_price_changes_that_change_either"] = float((ch0 | ch1)[:, 1:][pc].mean())
res["share_target_changes_without_price_change"] = float(((ch0 | ch1)[:, 1:] & ~pc).sum() / max((ch0 | ch1)[:, 1:].sum(), 1))


def S(p, m):
    out = []
    for k in range(2):
        y = np.clip(Y[..., k][m], -2, 2); q = np.clip(p[..., k][m], -2, 2); w = np.abs(y); W = w.sum()
        my, mq = (w * y).sum() / W, (w * q).sum() / W
        out.append((w * (y - my) * (q - mq)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (q - mq) ** 2).sum()))
    return round(float(np.mean(out)), 4)


bins = {"age_since_change(causal)": (age, [0, 1, 2, 5, 10, 30, 100, 10 ** 9]),
        "steps_to_next_change(noncausal)": (tonext, [0, 1, 2, 5, 10, 30, 100, 10 ** 9]),
        "epoch_length(noncausal)": (elen, [1, 2, 3, 6, 11, 31, 101, 10 ** 9])}
for nm, (v, edges) in bins.items():
    d = {}
    for a, b in zip(edges[:-1], edges[1:]):
        m = (v >= a) & (v < b)
        d[f"[{a},{b})"] = {"row_share": round(float(m.mean()), 4), "S_lgb_w": S(P["lgb_w"], m), "S_ridge_w": S(P["ridge_w"], m)}
    res[nm] = d
# last row of each epoch (just before a price change) vs first row
res["S_first_row_of_epoch"] = S(P["lgb_w"], age == 0)
res["S_last_row_of_epoch"] = S(P["lgb_w"], tonext == 0)
res["share_first_row_of_epoch"] = float((age == 0).mean())
# one row per epoch (the first) -- an event-time sampling of the same targets
# within-epoch share of prediction variance
for k in ("lgb_w",):
    p = P[k][..., 0]
    tot = 0; within = 0
    for s in range(n):
        e = eid[s]; cnt = np.bincount(e); mu = np.bincount(e, weights=p[s]) / np.maximum(cnt, 1)
        within += ((p[s] - mu[e]) ** 2).sum(); tot += ((p[s] - p[s].mean()) ** 2).sum()
    res[f"{k}_within_epoch_share_of_within_seq_pred_var"] = float(within / tot)
# smoothing the prediction within the epoch (causal: running mean since epoch start) -- metric response
pm = np.zeros_like(P["lgb_w"])
for s in range(n):
    e = eid[s]
    for k in range(2):
        c = np.cumsum(P["lgb_w"][s, :, k]); starts = np.r_[0, np.where(np.diff(e) != 0)[0] + 1]
        base = np.repeat(np.r_[0.0, c[starts[1:] - 1]], np.diff(np.r_[starts, L]))
        pm[s, :, k] = (c - base) / (age[s] + 1)
allm = np.ones((n, L), bool)
res["S_lgb_w"] = S(P["lgb_w"], allm)
res["S_lgb_w_running_mean_within_epoch(causal)"] = S(pm, allm)
json.dump(res, open(f"{OUT}/epoch.json", "w"), indent=1)
print(json.dumps(res, indent=1)); print("elapsed", time.time() - t_)
