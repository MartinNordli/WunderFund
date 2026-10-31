"""probe-lagcal: ORACLE gate for online per-sequence recalibration with lagged true labels.

At row s (per sequence, per target), fit y ~ a + b*p by |y|-weighted least squares on rows 99 <= r <= s-L
(L = 200) with exponential forgetting (half-life hl rows; row r weighted lambda^(s-r)), with a Gaussian
prior toward (a, b) = (0, 1) equal to N0 pseudo-rows whose p-moments and mean weight are the global
|y|-weighted ones. Output a + b*p_s. Labels: train split only (internal val = first 256 fold-0 train seqs,
same order as runs/cons-d7-1/stage0/parent_val.npy). Metric copied from eval/metric.py.
Writes runs/probe-lagcal/result.json.
"""
import json
from pathlib import Path

import numpy as np

REPO = Path("/cluster/home/martnal/WunderFund")
OUT = REPO / "runs" / "probe-lagcal"
R0, T, L = 99, 20000, 200
HLS = (500, 2000, 8000)
N0S = (200, 1000, 5000)
UNITS = (0.12543, 0.24133, 0.46854, 0.65687)

folds = np.load(REPO / "data/dev/train_folds.npy")
val = np.arange(len(folds))[folds == 0][:256]
assert np.all(np.diff(val) > 0)
Y = np.asarray(np.load(REPO / "data/dev/train_y.npy", mmap_mode="r")[val], dtype=np.float64)
P = np.load(REPO / "runs/cons-d7-1/stage0/parent_val.npy").astype(np.float64)
print("shapes", Y.shape, P.shape, "finite y", np.isfinite(Y[:, R0:]).mean(), "finite p", np.isfinite(P[:, R0:]).mean())
print("p rows<99 abs max", np.abs(P[:, :R0]).max(), "p rows>=19800 std", P[:, 19800:].std(0).mean() if True else 0)
assert Y.shape == P.shape == (256, T, 2)
Yc = np.clip(Y, -2, 2)
W = np.abs(Yc)


def seq_units(y):
    units = np.array(UNITS)
    out = np.empty(len(y), dtype=np.int64)
    for s in range(len(y)):
        t = y[s, R0:].ravel()
        t = t[t != 0]
        r = t[None] / units[:, None]
        resid = np.abs(r - np.round(r)).mean(1)
        out[s] = int(resid.argmin())
        assert resid[out[s]] < 0.05, (s, resid)
    return out


units = seq_units(Y)
print("unit counts", np.bincount(units, minlength=4))


def stats(y, p, sel=None):
    """Per-seq sufficient stats (n_seq, 2, 6) on rows R0.. (clipped y and p, w = |y|)."""
    y = np.clip(y[:, R0:], -2, 2)
    p = np.clip(p[:, R0:], -2, 2)
    w = np.abs(y)
    return np.stack([w.sum(1), (w * y).sum(1), (w * p).sum(1), (w * y * y).sum(1), (w * p * p).sum(1),
                     (w * y * p).sum(1)], -1)  # (n, 2, 6)


def wp_from(st):
    W_, Sy, Sp, Syy, Spp, Syp = (st.sum(0)[..., j] for j in range(6))
    my, mp = Sy / W_, Sp / W_
    rho = (Syp / W_ - my * mp) / np.sqrt((Syy / W_ - my * my) * (Spp / W_ - mp * mp))
    return float(rho.mean()), rho.tolist()


# global |y|-weighted moments of p (prior pseudo-rows) on rows R0..
w0, p0 = W[:, R0:], P[:, R0:]
wbar = w0.mean((0, 1))                        # mean weight per row, per target
mp = (w0 * p0).sum((0, 1)) / w0.sum((0, 1))
mpp = (w0 * p0 * p0).sum((0, 1)) / w0.sum((0, 1))
# global WLS fit (a*, b*) of y on p
my = (w0 * Yc[:, R0:]).sum((0, 1)) / w0.sum((0, 1))
cyp = (w0 * Yc[:, R0:] * p0).sum((0, 1)) / w0.sum((0, 1)) - my * mp
b_glob = cyp / (mpp - mp * mp)
a_glob = my - b_glob * mp
print("wbar", wbar, "mp", mp, "sd_p", np.sqrt(mpp - mp * mp), "global fit a,b", a_glob, b_glob)


def ew_stats(hl):
    """E[t] = sum_{R0<=r<=t} lam^(t-r) x_r for x = (w, wp, wy, wpp, wpy); returns lagged-and-decayed
    stats available at row s: lam^L * E[s-L] (zeros where s-L < R0). Shape (n, T, 2, 5)."""
    lam = 2.0 ** (-1.0 / hl)
    p, y, w = P, Yc, W
    x = np.stack([w, w * p, w * y, w * p * p, w * p * y], -1)  # (n, T, 2, 5)
    x[:, :R0] = 0.0
    E = np.empty_like(x)
    acc = np.zeros(x[:, 0].shape)
    for t in range(T):
        acc = lam * acc + x[:, t]
        E[:, t] = acc
    out = np.zeros_like(E)
    out[:, L:] = (lam ** L) * E[:, :-L]
    return out


def calibrated(S, n0, prior=(0.0, 1.0)):
    """theta = (A + P0)^-1 (c + P0 theta0) per (seq, row, target)."""
    k = n0 * wbar  # (2,)
    a0 = np.asarray(prior[0]) * np.ones(2)
    b0 = np.asarray(prior[1]) * np.ones(2)
    A11 = S[..., 0] + k
    A12 = S[..., 1] + k * mp
    A22 = S[..., 3] + k * mpp
    # prior pseudo-rows: y = a0 + b0 p  ->  c0 = k*[a0 + b0 mp, a0 mp + b0 mpp]
    c1 = S[..., 2] + k * (a0 + b0 * mp)
    c2 = S[..., 4] + k * (a0 * mp + b0 * mpp)
    det = A11 * A22 - A12 * A12
    a = (A22 * c1 - A12 * c2) / det
    b = (A11 * c2 - A12 * c1) / det
    return a + b * P, a, b


def wp_seqs(pred, idx=None):
    st = stats(Y, pred)
    if idx is not None:
        st = st[idx]
    return wp_from(st)


halves = {"A": np.arange(128), "B": np.arange(128, 256)}
res = {"n_seq": 256, "rows": f"{R0}..{T - 1}", "lag": L, "unit_counts": np.bincount(units, minlength=4).tolist()}
base_st = stats(Y, P)
res["baseline"] = {"wp": wp_from(base_st)[0], "t0t1": wp_from(base_st)[1],
                   "by_unit": {str(u): wp_from(base_st[units == g])[0] for g, u in enumerate(UNITS)},
                   "halves": {h: wp_from(base_st[i])[0] for h, i in halves.items()}}
print("baseline", res["baseline"])

settings, per_seq = {}, {}
partial = {}
for hl in HLS:
    S = ew_stats(hl)
    for n0 in N0S:
        for pname, prior in (("p01", (0.0, 1.0)), ("pglob", (a_glob, b_glob))):
            if pname == "pglob" and n0 != 1000:
                continue
            pred, a, b = calibrated(S, n0, prior)
            st = stats(Y, pred)
            key = f"hl{hl}_n0{n0}" + ("" if pname == "p01" else "_pglob")
            per_seq[key] = st
            wp, rr = wp_from(st)
            settings[key] = {"wp": wp, "gain": wp - res["baseline"]["wp"], "t0t1": rr,
                             "by_unit": {str(u): wp_from(st[units == g])[0] - res["baseline"]["by_unit"][str(u)]
                                         for g, u in enumerate(UNITS)},
                             "halves_gain": {h: wp_from(st[i])[0] - res["baseline"]["halves"][h] for h, i in halves.items()},
                             "b_median": float(np.median(b[:, 2000:])), "b_iqr": [float(np.quantile(b[:, 2000:], q)) for q in (0.25, 0.75)]}
            print(key, json.dumps(settings[key]), flush=True)
    # partial correlation of lagged EW residual mean with current residual (given p), weight |y|
    e = Yc - (a_glob + b_glob * P)  # globally calibrated residual (orthogonal to p under w)
    lam = 2.0 ** (-1.0 / hl)
    m = (S[..., 2] - a_glob * S[..., 0] - b_glob * S[..., 1]) / np.maximum(S[..., 0], 1e-12)  # lagged w-mean residual
    ok = S[..., 0] > 0
    pr = []
    for k in range(2):
        sl = (slice(None), slice(R0, None), k)
        w_, e_, m_, p_, o_ = W[sl], e[sl], m[sl], P[sl], ok[sl]
        w_, e_, m_, p_ = w_[o_], e_[o_], m_[o_], p_[o_]
        X = np.stack([np.ones_like(p_), p_], 1)
        sw = np.sqrt(w_)
        beta = np.linalg.lstsq(X * sw[:, None], m_ * sw, rcond=None)[0]
        mr = m_ - X @ beta
        betae = np.linalg.lstsq(X * sw[:, None], e_ * sw, rcond=None)[0]
        er = e_ - X @ betae
        pr.append(float((w_ * mr * er).sum() / np.sqrt((w_ * mr * mr).sum() * (w_ * er * er).sum())))
    partial[f"hl{hl}"] = {"t0": pr[0], "t1": pr[1]}
    print("partial", hl, pr, flush=True)
    del S

res["settings"] = settings
res["partial_corr_lagged_resid_mean_vs_current_resid"] = partial

# cross-validated choice among the 9 p01 settings: select on one half, evaluate on the other
keys9 = [k for k in settings if not k.endswith("_pglob")]
cv = {}
for sel, ev in (("A", "B"), ("B", "A")):
    best = max(keys9, key=lambda k: settings[k]["halves_gain"][sel])
    cv[f"select_{sel}_eval_{ev}"] = {"chosen": best, "gain_on_eval": settings[best]["halves_gain"][ev]}
cv["mean_cv_gain"] = float(np.mean([v["gain_on_eval"] for v in cv.values()]))
res["cv"] = cv
best = max(keys9, key=lambda k: settings[k]["gain"])
res["best_in_sample"] = {"key": best, "gain": settings[best]["gain"]}
res["gate"] = {"threshold": 0.003, "pass": bool(cv["mean_cv_gain"] >= 0.003 and settings[best]["gain"] >= 0.003)}
(OUT / "result.json").write_text(json.dumps(res, indent=1))
print(json.dumps({"baseline": res["baseline"]["wp"], "best": res["best_in_sample"], "cv": cv, "gate": res["gate"]}, indent=1))
