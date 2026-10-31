"""Causal per-row input features for sig-4 (pre-whitened innovations + exact event bits).

Innovation of column j at step t (t >= 1):
    e_j = clip((x_t - phi_j * x_{t-1} - c_j) / sigma_j, -5, 5),  e_j = 0 at the first row of a sequence.
(phi_j, c_j, sigma_j) is a global AR(1) fit with intercept, pooled over TRAIN sequences only (never
search/vault, never the internal validation sequences).

Event bits (exact float equality against the previous row; 0 at the first row):
    i0_price_changed : any of i0 p0-p21 (cols 0-21) changed
    i1_price_changed : any of i1 p0-p21 (cols 52-73) changed
    i0_trade_changed : any of i0 dp0-dp3, dv0-dv3 (cols 44-51, the i0 trade group) changed

Sentinel hygiene (d-6, optional): a5/a6/a7 (cols 109-111, SENT_SPAN) hold the QuantileTransformer
floor -5.1993 in 12-36% of rows ("missing"). With it on, for those columns s_j = (x_j <= SENT_THR) is
an extra input bit, x_j is replaced by x~_j = the last non-sentinel value (0 before the first one) in
both the raw slot and the innovation, e_j is computed on x~ with (phi, c, sigma) refitted on
transitions where both rows are non-sentinel, and e_j = 0 on sentinel rows. (Other columns reach the
floor in < 0.01% of rows and are left alone.)
"""
import numpy as np

I0_PRICE = (0, 22)
I1_PRICE = (52, 74)
I0_TRADE = (44, 52)
EVENT_GROUPS = (I0_PRICE, I1_PRICE, I0_TRADE)
E_CLIP = 5.0
SENT_SPAN = (109, 112)
SENT_THR = -5.19


def fit_ar1(X, idx, n_seqs=512, seed=0, sentinel=False):
    """Pooled AR(1)-with-intercept per column over all within-sequence (x_{t-1}, x_t) pairs
    (with sentinel=True, the SENT_SPAN columns use only pairs where neither row is a sentinel).

    Returns dict of float32 arrays (112,): phi, c, sigma (innovation std)."""
    idx = np.sort(np.random.default_rng(seed).choice(np.asarray(idx), min(n_seqs, len(idx)), replace=False))
    nf = X.shape[2]
    n = np.zeros(nf)
    sx, sy, sxx, sxy, syy = (np.zeros(nf) for _ in range(5))
    for i in range(0, len(idx), 32):
        xb = np.asarray(X[idx[i:i + 32]], dtype=np.float64)
        a, b = xb[:, :-1].reshape(-1, nf), xb[:, 1:].reshape(-1, nf)
        w = np.ones_like(a)
        if sentinel:
            lo, hi = SENT_SPAN
            w[:, lo:hi] = (a[:, lo:hi] > SENT_THR) & (b[:, lo:hi] > SENT_THR)
        n += w.sum(0)
        sx += (w * a).sum(0); sy += (w * b).sum(0)
        sxx += (w * a * a).sum(0); sxy += (w * a * b).sum(0); syy += (w * b * b).sum(0)
    mx, my = sx / n, sy / n
    vx, vy, cxy = sxx / n - mx * mx, syy / n - my * my, sxy / n - mx * my
    phi = np.where(vx > 1e-12, cxy / np.maximum(vx, 1e-12), 0.0)
    c = my - phi * mx
    resid_var = np.maximum(vy - phi * cxy, 1e-8)
    return {"phi": phi.astype(np.float32), "c": c.astype(np.float32),
            "sigma": np.sqrt(resid_var).astype(np.float32), "n_pairs": int(n.max()), "n_seqs": int(len(idx)),
            "idx": idx}


def sentinel_fill_np(x):
    """Reference (row loop) for one sequence: (x with SENT_SPAN forward-filled, sentinel bits (T, 3))."""
    x = x.astype(np.float32).copy()
    lo, hi = SENT_SPAN
    s = x[:, lo:hi] <= SENT_THR
    last = np.zeros(hi - lo, np.float32)
    for t in range(len(x)):
        last = np.where(s[t], last, x[t, lo:hi])
        x[t, lo:hi] = last
    return x, s.astype(np.float32)


def innovations_np(x, phi, c, sigma, sentinel=False):
    """Reference numpy implementation for one sequence x (T, 112) -> (T, 112 + 3) float32
    (with sentinel=True: (T, 112 [filled x] + 112 + 3 + 3), the full GRU input)."""
    if sentinel:
        xf, s = sentinel_fill_np(x)
        f = innovations_np(xf, phi, c, sigma)
        lo, hi = SENT_SPAN
        f[:, lo:hi] *= 1 - s
        return np.concatenate([xf, f, s], 1)
    x = x.astype(np.float32)
    prev = np.vstack([np.zeros((1, x.shape[1]), np.float32), x[:-1]])
    seen = np.ones((len(x), 1), np.float32)
    seen[0] = 0
    e = np.clip((x - phi * prev - c) * (np.float32(1) / sigma), -E_CLIP, E_CLIP) * seen
    bits = [np.any(x[:, a:b] != prev[:, a:b], 1, keepdims=True).astype(np.float32) * seen
            for a, b in EVENT_GROUPS]
    return np.concatenate([e, *bits], 1)
