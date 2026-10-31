"""Leak check for the lagged-label oracle. Targets are constant within i0 price epochs (I-9) and look forward
in event time, so a label y_r with r <= s-200 can still contain information from after row s when few
i0 price changes happen in (r, s] (long epochs, large-unit sequences). Here:
 (1) |y|-weighted share of rows where (s-200, s] contains no i0 price change (then y_{s-200} = y_s exactly),
     per unit group; WP gain of the hl500/N0=1000 oracle split by that condition.
 (2) Event-lag oracle: lagged rows r must satisfy r <= s-200 AND at least K i0 price changes in (r, s],
     K in (0, 1, 3, 10, 30, 100). If the gain vanishes as K grows, it came from unresolved (future) label info.
Price change at t: any of X[t, 0:22] (i0_p0..i0_p21) differs from X[t-1]. Writes result_leak.json."""
import json
from pathlib import Path

import numpy as np

REPO = Path("/cluster/home/martnal/WunderFund")
OUT = REPO / "runs" / "probe-lagcal"
R0, T, L, HL, N0 = 99, 20000, 200, 500, 1000
UNITS = (0.12543, 0.24133, 0.46854, 0.65687)

folds = np.load(REPO / "data/dev/train_folds.npy")
val = np.arange(len(folds))[folds == 0][:256]
Y = np.clip(np.asarray(np.load(REPO / "data/dev/train_y.npy", mmap_mode="r")[val], dtype=np.float64), -2, 2)
P = np.load(REPO / "runs/cons-d7-1/stage0/parent_val.npy").astype(np.float64)
W = np.abs(Y)
Xm = np.load(REPO / "data/dev/train_X.npy", mmap_mode="r")
pch = np.zeros((256, T), bool)
for i, g in enumerate(val):
    xp = np.asarray(Xm[g, :, :22])
    pch[i, 1:] = (xp[1:] != xp[:-1]).any(1)
N = np.cumsum(pch, 1)  # events in (r, s] = N[s] - N[r]
print("price changes per seq: median", np.median(N[:, -1]), flush=True)


def seq_units(y):
    units = np.array(UNITS)
    out = np.empty(len(y), dtype=np.int64)
    for s in range(len(y)):
        t = y[s, R0:].ravel()
        t = t[(t != 0) & (np.abs(t) < 2)]
        r = t[None] / units[:, None]
        out[s] = int(np.abs(r - np.round(r)).mean(1).argmin())
    return out


units = seq_units(Y)


def wp_rows(pred, m):
    """Pooled WP mean over targets, restricted to rows mask m (n, T) (rows < R0 excluded)."""
    m = m.copy()
    m[:, :R0] = False
    out = []
    for k in range(2):
        y, p = Y[..., k][m], np.clip(pred[..., k][m], -2, 2)
        w = np.abs(y)
        y, p = y - (w * y).sum() / w.sum(), p - (w * p).sum() / w.sum()
        out.append((w * y * p).sum() / np.sqrt((w * y * y).sum() * (w * p * p).sum()))
    return float(np.mean(out))


w0, p0 = W[:, R0:], P[:, R0:]
wbar = w0.mean((0, 1))
mp = (w0 * p0).sum((0, 1)) / w0.sum((0, 1))
mpp = (w0 * p0 * p0).sum((0, 1)) / w0.sum((0, 1))

lam = 2.0 ** (-1.0 / HL)
x = np.stack([W, W * P, W * Y, W * P * P, W * P * Y], -1)
x[:, :R0] = 0.0
E = np.empty_like(x)
acc = np.zeros(x[:, 0].shape)
for t in range(T):
    acc = lam * acc + x[:, t]
    E[:, t] = acc
del x


def lagged(K):
    """Stats over rows r <= c(s) = min(s-L, last r with N[s]-N[r] >= K), decayed by lam^(s-c)."""
    S = np.zeros_like(E)
    s_idx = np.arange(T)
    for i in range(256):
        c = s_idx - L
        if K > 0:
            ce = np.searchsorted(N[i], N[i] - K, side="right") - 1
            ce = np.where(N[i] >= K, ce, -1)
            c = np.minimum(c, ce)
        ok = c >= 0
        S[i, ok] = E[i, c[ok]] * (lam ** (s_idx[ok] - c[ok]))[:, None, None]
    return S


def affine(S):
    k = N0 * wbar
    A11, A12, A22 = S[..., 0] + k, S[..., 1] + k * mp, S[..., 3] + k * mpp
    c1, c2 = S[..., 2] + k * mp, S[..., 4] + k * mpp
    det = A11 * A22 - A12 * A12
    return ((A22 * c1 - A12 * c2) + (A11 * c2 - A12 * c1) * P) / det


allm = np.ones((256, T), bool)
nochg = np.zeros((256, T), bool)  # no i0 price change in (s-200, s]
nochg[:, L:] = (N[:, L:] - N[:, :-L]) == 0
res = {"same_epoch_200_weighted_share": {}, "same_epoch_200_y_equal_share": {}}
for g, u in enumerate(UNITS):
    sel = (units == g)[:, None] & allm
    sel[:, :R0] = False
    w = W.sum(-1)
    res["same_epoch_200_weighted_share"][str(u)] = float((w * (nochg & sel)).sum() / (w * sel).sum())
    eq = (Y[:, L:] == Y[:, :-L]).all(-1)
    s2 = sel[:, L:]
    res["same_epoch_200_y_equal_share"][str(u)] = float((w[:, L:] * (eq & s2)).sum() / (w[:, L:] * s2).sum())
print(res, flush=True)

base = {"all": wp_rows(P, allm), "nochg": wp_rows(P, nochg), "chg": wp_rows(P, ~nochg)}
res["baseline"] = base
res["event_lag"] = {}
for K in (0, 1, 3, 10, 30, 100):
    pred = affine(lagged(K))
    r = {"gain_all": wp_rows(pred, allm) - base["all"],
         "by_unit": [wp_rows(pred, allm & (units == g)[:, None]) - wp_rows(P, allm & (units == g)[:, None]) for g in range(4)]}
    if K == 0:
        r["gain_rows_nochg200"] = wp_rows(pred, nochg) - base["nochg"]
        r["gain_rows_chg200"] = wp_rows(pred, ~nochg) - base["chg"]
    res["event_lag"][f"K{K}"] = r
    print(K, r, flush=True)
(OUT / "result_leak.json").write_text(json.dumps(res, indent=1))
