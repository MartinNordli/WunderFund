"""Feature semantics on a random sample of train sequences.

Outputs runs/explore/features.json: per-column stats, group change co-occurrence, i0==i1 equality,
value codebook (normal-quantile grid test), drift (variogram) of price-like columns, a0-a7 behaviour,
sentinel values, and simple feature-target correlations.
"""
import json, os, time
import numpy as np
from math import erf, sqrt

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/explore")
NS = int(os.environ.get("NS", 240))
t0_ = time.time()
X = np.load(f"{D}/train_X.npy", mmap_mode="r")
Y = np.load(f"{D}/train_y.npy", mmap_mode="r")
names = json.load(open(f"{D}/meta.json"))["features"]
rng = np.random.default_rng(1)
idx = np.sort(rng.choice(X.shape[0], NS, replace=False))
x = np.stack([np.asarray(X[i]) for i in idx])  # (NS, 20000, 112)
y = np.stack([np.asarray(Y[i]) for i in idx])
print("loaded", x.shape, time.time() - t0_, flush=True)
res = {"n_seq_sample": NS}

G = {
    "i0_pbid": range(0, 11), "i0_pask": range(11, 22), "i0_vbid": range(22, 33), "i0_vask": range(33, 44),
    "i0_dp": range(44, 48), "i0_dv": range(48, 52),
    "i1_pbid": range(52, 63), "i1_pask": range(63, 74), "i1_vbid": range(74, 85), "i1_vask": range(85, 96),
    "i1_dp": range(96, 100), "i1_dv": range(100, 104),
}
for j in range(104, 112):
    G[names[j]] = range(j, j + 1)

# ---- per-column statistics
cols = {}
flat = x.reshape(-1, 112)
sub = flat[rng.integers(0, flat.shape[0], 3_000_000)]
SENT = -5.1993
for j in range(112):
    c = sub[:, j]
    xs = x[:, :, j]
    seq_mean = xs.mean(1)
    within_std = xs.std(1).mean()
    cols[names[j]] = {
        "mean": float(c.mean()), "std": float(c.std()), "min": float(c.min()), "max": float(c.max()),
        "q01": float(np.quantile(c, 0.01)), "q50": float(np.median(c)), "q99": float(np.quantile(c, 0.99)),
        "frac_sentinel_m5.1993": float(np.mean(np.abs(c - SENT) < 1e-3)),
        "frac_pos5.1993": float(np.mean(np.abs(c - 5.1993) < 1e-3)),
        "frac_zero": float(np.mean(c == 0)),
        "frac_steps_changed": float(np.mean(xs[:, 1:] != xs[:, :-1])),
        "between_seq_var_share": float(seq_mean.var() / c.var()),
        "mean_within_seq_std": float(within_std),
        "median_n_distinct_per_seq": float(np.median([len(np.unique(xs[s])) for s in range(0, NS, 8)])),
        "corr_with_step": float(np.mean([np.corrcoef(xs[s], np.arange(20000))[0, 1] if xs[s].std() > 0 else 0
                                         for s in range(0, NS, 8)])),
    }
res["columns"] = cols
print("cols", time.time() - t0_, flush=True)

# ---- group change co-occurrence: when a group changes, how many of its columns change
grp = {}
chg = (x[:, 1:] != x[:, :-1])  # (NS, 19999, 112)
for g, r in G.items():
    r = list(r)
    cg = chg[:, :, r]
    anyc = cg.any(-1)
    grp[g] = {"frac_steps_any_change": float(anyc.mean()),
              "mean_frac_cols_changed_given_any": float(cg[anyc].mean()) if anyc.any() else None}
res["groups"] = grp
# co-occurrence of group changes
gnames = ["i0_pbid", "i0_pask", "i0_vbid", "i0_vask", "i0_dp", "i0_dv", "i1_pbid", "i1_pask", "i1_dp", "a7"]
A = np.stack([chg[:, :, list(G[g])].any(-1).ravel() for g in gnames], 1)
co = {}
for a in range(len(gnames)):
    for b in range(len(gnames)):
        if a != b:
            pa = A[:, a].mean()
            co[f"P({gnames[b]} chg | {gnames[a]} chg)"] = float((A[:, a] & A[:, b]).mean() / max(pa, 1e-12))
res["group_change_conditional"] = co
del chg, A

# ---- i0 vs i1 identity of price vectors
eq = {}
for nm, a, b in [("pbid", slice(0, 11), slice(52, 63)), ("pask", slice(11, 22), slice(63, 74)),
                 ("dp", slice(44, 48), slice(96, 100)), ("vbid", slice(22, 33), slice(74, 85))]:
    e = np.all(x[:, :, a] == x[:, :, b], -1)
    eq[nm] = {"frac_rows_i0_eq_i1": float(e.mean()),
              "per_seq_frac_q": [float(v) for v in np.quantile(e.mean(1), [0, .1, .25, .5, .75, .9, 1])]}
res["i0_equals_i1"] = eq

# ---- codebook test for price-like values: are values on a normal-quantile grid k/N?
from statistics import NormalDist
nd = NormalDist()
pv = np.unique(np.concatenate([x[:, ::50, list(range(0, 22)) + list(range(52, 74))].ravel(),
                               x[:, ::50, list(range(44, 48))].ravel()]))
res["price_n_distinct_values_pooled"] = int(len(pv))
cdf = np.array([nd.cdf(float(v)) for v in pv])
grid = {}
for N in [99, 100, 101, 198, 199, 200, 201, 396, 400, 999, 1000]:
    k = cdf * N
    grid[str(N)] = float(np.mean(np.abs(k - np.round(k)) < 0.02))
res["price_codebook_frac_on_grid_k_over_N(tol0.02)"] = grid
res["price_values_symmetric_frac"] = float(np.mean(np.isin(np.round(pv, 4), np.round(-pv, 4))))
vv = np.unique(x[:, ::50, 22:44].ravel())
res["vol_n_distinct_values_pooled"] = int(len(vv))
av = {names[j]: int(len(np.unique(x[:, ::10, j]))) for j in range(104, 112)}
res["a_n_distinct_values_pooled_sub"] = av

# ---- do price-like columns drift (level) or stay stationary (relative)? variogram
vg = {}
for g in ["i0_pbid", "i0_pask", "i0_dp", "i1_pbid", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"]:
    r = list(G[g])
    xs = x[:, :, r].astype(np.float64)
    tot = xs.reshape(-1, len(r)).var(0).sum()
    vg[g] = {str(l): float(np.mean(((xs[:, l:] - xs[:, :-l]) ** 2).sum(-1)) / (2 * tot))
             for l in [1, 10, 100, 1000, 5000, 15000]}
res["variogram_over_2var(1.0=independent)"] = vg

# ---- direction structure: on bid-group change events, correlation of deltas between columns
for g in ["i0_pbid", "i0_pask"]:
    r = list(G[g])
    d = np.diff(x[:, :, r], axis=1).reshape(-1, len(r))
    d = d[np.any(d != 0, 1)]
    C = np.corrcoef(d.T)
    ev = np.linalg.eigvalsh(C)[::-1]
    res[f"{g}_delta_corr_eig_share"] = [float(v) for v in ev / ev.sum()]
    res[f"{g}_delta_first_pc_signs"] = [float(v) for v in np.linalg.eigh(C)[1][:, -1]]
    lv = x[:, :, r].reshape(-1, len(r))[::13]
    Cl = np.corrcoef(lv.T)
    evl = np.linalg.eigvalsh(Cl)[::-1]
    res[f"{g}_level_corr_eig_share"] = [float(v) for v in evl / evl.sum()]

# ---- feature/target correlations: level, within-seq demeaned level, and past change over 10/100 steps
ft = {}
yy = y[:, 99:, :].astype(np.float64)
for j in range(112):
    xs = x[:, 99:, j].astype(np.float64)
    xw = xs - xs.mean(1, keepdims=True)
    yw = yy - yy.mean(1, keepdims=True)
    d10 = x[:, 99:, j] - x[:, 89:-10, j]
    d100 = np.concatenate([np.zeros((NS, 1)), (x[:, 99:, j] - x[:, :-99, j])[:, :-1]], 1)  # lag-99 change
    row = {}
    for k, tn in enumerate(["t0", "t1"]):
        row[tn] = {"lvl": float(np.corrcoef(xs.ravel()[::7], yy[:, :, k].ravel()[::7])[0, 1]),
                   "within": float(np.corrcoef(xw.ravel()[::7], yw[:, :, k].ravel()[::7])[0, 1]),
                   "d10": float(np.corrcoef(d10.ravel()[::7], yy[:, :, k].ravel()[::7])[0, 1]),
                   "d99": float(np.corrcoef(d100.ravel()[::7], yy[:, :, k].ravel()[::7])[0, 1])}
    ft[names[j]] = row
res["feature_target_corr"] = ft
# per-sequence target scale vs per-sequence feature stats (does any feature encode sequence volatility?)
sy = y[:, 99:, 0].std(1)
res["corr_seqstd_t0_vs_seqmean_feature"] = {names[j]: float(np.corrcoef(sy, x[:, :, j].mean(1))[0, 1]) for j in range(112)}
res["corr_seqstd_t0_vs_seqstd_feature"] = {names[j]: float(np.corrcoef(sy, x[:, :, j].std(1))[0, 1]) if x[:, :, j].std(1).std() > 0 else 0.0 for j in range(112)}
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(f"{OUT}/features.json", "w"), indent=1)
print("elapsed", time.time() - t0_)
