"""Target structure on ALL train-split sequences (labels exist only for train).

Outputs runs/explore/targets.json. Covers moments, tails, clip share, zeros, discreteness
(per-sequence unit), t0/t1 relation, autocorrelation over lags, step dependence, and
between- vs within-sequence variance.
"""
import json, os, time
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/explore")
t_start = time.time()
Y = np.load(f"{D}/train_y.npy", mmap_mode="r")
n = Y.shape[0]
Y = np.asarray(Y[:, 99:, :], dtype=np.float32)  # required rows only (steps 99..19999)
print("loaded", Y.shape, time.time() - t_start, flush=True)
res = {"n_seq": int(n), "rows_per_seq": int(Y.shape[1])}

def q(a):
    qs = [0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1]
    return dict(zip([str(x) for x in qs], [float(v) for v in np.quantile(a, qs)]))

rng = np.random.default_rng(0)
for k, name in enumerate(["t0", "t1"]):
    t = Y[:, :, k]
    flat = t.ravel()
    sub = flat[rng.integers(0, flat.size, 20_000_000)]
    r = {
        "mean": float(flat.mean(dtype=np.float64)), "std": float(flat.std(dtype=np.float64)),
        "skew": float(((sub - sub.mean()) ** 3).mean() / sub.std() ** 3),
        "kurt_excess": float(((sub - sub.mean()) ** 4).mean() / sub.std() ** 4 - 3),
        "quantiles": q(sub),
        "frac_abs_gt2": float(np.mean(np.abs(flat) > 2)),
        "frac_abs_gt1": float(np.mean(np.abs(flat) > 1)),
        "frac_zero": float(np.mean(flat == 0)),
        "frac_nonfinite": float(np.mean(~np.isfinite(flat))),
    }
    # weight share: metric weight w = |clip(y)|; share of total weight from rows with |y| >= 1, >=2
    yc = np.clip(sub, -2, 2); w = np.abs(yc)
    r["weight_share_abs_ge1"] = float(w[np.abs(yc) >= 1].sum() / w.sum())
    r["weight_share_clipped"] = float(w[np.abs(sub) > 2].sum() / w.sum())
    # per-sequence statistics
    sm, ss = t.mean(1), t.std(1)
    r["per_seq_mean_q"] = q(sm); r["per_seq_std_q"] = q(ss)
    r["between_seq_var_share"] = float(sm.var() / flat.var())
    r["per_seq_frac_zero_q"] = q((t == 0).mean(1))
    # discreteness: per-sequence number of distinct values and smallest nonzero |value|
    nd, unit, intness = [], [], []
    for s in range(0, n, 7):
        v = np.unique(t[s])
        nd.append(len(v))
        nz = np.abs(v[v != 0])
        if len(nz):
            u = nz.min(); unit.append(u)
            intness.append(float(np.mean(np.abs(v / u - np.round(v / u)) < 1e-3)))
    r["per_seq_n_distinct_q"] = q(np.array(nd)); r["per_seq_min_nonzero_abs_q"] = q(np.array(unit))
    r["per_seq_frac_values_integer_multiple_of_min"] = q(np.array(intness))
    r["frac_steps_value_changes"] = float(np.mean(t[:, 1:] != t[:, :-1]))
    # autocorrelation within sequence (demeaned by global mean), pooled
    tc = t - flat.mean(dtype=np.float64)
    var = float(np.mean(tc.astype(np.float64) ** 2))
    acf = {}
    for lag in [1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 60, 75, 100, 150, 200, 300, 500, 700, 1000, 2000, 5000]:
        acf[str(lag)] = float(np.mean((tc[:, lag:] * tc[:, :-lag]).astype(np.float64)) / var)
    r["acf"] = acf
    # acf after removing per-sequence mean (within-sequence only)
    tw = t - sm[:, None]
    varw = float(np.mean(tw.astype(np.float64) ** 2))
    r["acf_within"] = {str(l): float(np.mean((tw[:, l:] * tw[:, :-l]).astype(np.float64)) / varw)
                       for l in [1, 5, 10, 20, 50, 100, 200, 500, 1000, 5000]}
    # step dependence: variance and mean per block of 1000 steps (steps 99..)
    blocks = {}
    for b0 in range(0, t.shape[1], 2000):
        blk = t[:, b0:b0 + 2000]
        blocks[str(b0 + 99)] = {"mean": float(blk.mean(dtype=np.float64)), "std": float(blk.std(dtype=np.float64)),
                                "frac_zero": float(np.mean(blk == 0)), "frac_abs_gt2": float(np.mean(np.abs(blk) > 2))}
    r["by_step_block2000"] = blocks
    # last steps: does the target become degenerate near the end (horizon runs past 19999)?
    tail = {}
    for st in [19900, 19950, 19980, 19990, 19995, 19999]:
        col = t[:, st - 99]
        tail[str(st)] = {"std": float(col.std()), "frac_zero": float(np.mean(col == 0))}
    r["tail_steps"] = tail
    res[name] = r
    print(name, "done", time.time() - t_start, flush=True)

t0, t1 = Y[:, :, 0], Y[:, :, 1]
res["corr_t0_t1"] = float(np.corrcoef(t0.ravel()[::7], t1.ravel()[::7])[0, 1])
res["frac_t0_eq_t1"] = float(np.mean(t0 == t1))
# cross-correlation t0[s] vs t1[s+lag]
c0, c1 = t0 - t0.mean(), t1 - t1.mean()
s0, s1 = c0.std(), c1.std()
xc = {}
for lag in [-500, -200, -100, -50, -20, -10, -5, -1, 0, 1, 5, 10, 20, 50, 100, 200, 500]:
    if lag >= 0:
        a, b = c0[:, :c0.shape[1] - lag], c1[:, lag:]
    else:
        a, b = c0[:, -lag:], c1[:, :lag]
    xc[str(lag)] = float(np.mean((a * b).astype(np.float64)) / (s0 * s1))
res["xcorr_t0_s_t1_s_plus_lag"] = xc
# ratio of per-sequence std t1/t0 (scale relation) and per-seq min-nonzero ratio
r01 = t1.std(1) / np.maximum(t0.std(1), 1e-12)
res["per_seq_std_ratio_t1_over_t0_q"] = q(r01)
res["corr_per_seq_std_t0_t1"] = float(np.corrcoef(t0.std(1), t1.std(1))[0, 1])
# clipped-weighted correlation between t0 and t1 (what predicting t1 with t0 would score)
from numpy import clip
ya, yb = clip(t0.ravel()[::5], -2, 2), clip(t1.ravel()[::5], -2, 2)
def wp(y, p):
    w = np.abs(y); W = w.sum(); my = (w * y).sum() / W; mp = (w * p).sum() / W
    return float((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))
res["wp_t1_using_t0_as_pred"] = wp(yb, ya)
res["wp_t0_using_t1_as_pred"] = wp(ya, yb)
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(f"{OUT}/targets.json", "w"), indent=1)
print(json.dumps(res, indent=1))
print("elapsed", time.time() - t_start)
