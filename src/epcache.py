"""deny-13: per-sequence episodic cache keyed by exact book state (Grave et al. continuous cache).

Outcomes are observable (features only), never labels:
  m0[s]   = decoded i0 quote move at row s (fixed linear decoder on the 52 i0 code differences
            z_s - z_{s-1}, fit once on train; 0 on rows without an i0 price change), M0 = cumsum m0
  m1[s]   = the same decoder on i1 transitions (shared encoding, I-10), M1 = cumsum m1
  E0[s]   = cumulative count of i0 price changes
For horizon H in HORIZONS, row r's outcome (M0, M1, E0)[r+H] - (.)[r] matures at step r+H and is then
added to the accumulators of row r's key. Keys: fine = exact i0 price codes (22) + i0 dp (4);
coarse = i0 dp (4) only.

Per row s, per key level (fine, coarse), features (N_PER_KEY = 11):
  log1p(matured count at H=HORIZONS[0]),
  shrunk means (sum + LAM * g) / (n + LAM) of the 3 outcomes at the 3 horizons (g = the sequence's
  global matured mean, the fallback at count 0; 0 before anything matured),
  log1p(steps since the key's previous visit) (log1p(GAP_CAP) if never visited).
`seq_features` is the vectorized (batch) version; `CacheRow` in src/solution_epcache.py is the
row-by-row numpy reference used at inference (tests/test_epcache.py checks they agree).
"""
import numpy as np

HORIZONS = (50, 150, 500)
LAM = 3.0
GAP_CAP = 20000.0
I0P, I0DP = np.arange(0, 22), np.arange(44, 48)
I1_OFF = 52
N_OUT = 3
N_PER_KEY = 1 + N_OUT * len(HORIZONS) + 1
N_FEAT = 2 * N_PER_KEY


def _cols(base):  # p0-21, v0-21, dp0-3, dv0-3 of one instrument (i0 base 0, i1 base 52)
    return np.r_[base:base + 22, base + 22:base + 44, base + 44:base + 48, base + 48:base + 52]


I0_COLS, I1_COLS = _cols(0), _cols(52)


def feature_names():
    names = []
    for lvl in ("fine", "coarse"):
        names.append(f"{lvl}_lcount")
        for o in ("m0", "m1", "nev"):
            for H in HORIZONS:
                names.append(f"{lvl}_{o}_H{H}")
        names.append(f"{lvl}_lgap")
    return names


def move_labels(y):
    """Integer target changes dk0, dk1 at rows 1..T-1, from train labels (for the decoder fit only)."""
    y = np.asarray(y, np.float64)
    nz = np.abs(y[y != 0])
    u = nz.min() if len(nz) else 1.0
    k = np.round(y / u)
    return k[1:, 0] - k[:-1, 0], k[1:, 1] - k[:-1, 1]


def event_mask(x, base):
    ev = np.zeros(len(x), bool)
    p = x[:, base:base + 22]
    ev[1:] = np.any(p[1:] != p[:-1], 1)
    return ev


def fit_decoder(X, Y, idx, ridge=1e-3):
    """Linear decoder (52 code differences -> clip(dk1 - dk0, -4, 4) / 2) on i0 price-change rows of the
    train sequences idx. Returns w (52,), b (scalar) in raw feature units, float64."""
    A, t = [], []
    for s in idx:
        x = np.asarray(X[s], np.float64)
        ev = event_mask(x, 0)
        dk0, dk1 = move_labels(Y[s])
        dz = x[1:, I0_COLS] - x[:-1, I0_COLS]
        A.append(dz[ev[1:]])
        t.append(np.clip(dk1 - dk0, -4, 4)[ev[1:]] / 2)
    A, t = np.concatenate(A), np.concatenate(t)
    mu, sd = A.mean(0), A.std(0) + 1e-6
    Z = np.c_[(A - mu) / sd, np.ones(len(A))]
    G = Z.T @ Z + ridge * len(Z) * np.diag(np.r_[np.ones(A.shape[1]), 0.0])
    beta = np.linalg.solve(G, Z.T @ t)
    w = beta[:-1] / sd
    b = beta[-1] - (mu * w).sum()
    return w, float(b), A, t


def decode_moves(x, w, b):
    """Per-row decoded moves m0, m1 (0 off-event) and i0 event mask, float64."""
    x = np.asarray(x, np.float64)
    out = []
    for base, cols in ((0, I0_COLS), (I1_OFF, I1_COLS)):
        ev = event_mask(x, base)
        m = np.zeros(len(x))
        dz = x[1:, cols] - x[:-1, cols]
        m[1:] = np.where(ev[1:], dz @ w + b, 0.0)
        out.append((m, ev))
    return out[0][0], out[1][0], out[0][1]


def _key_ids(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    v = a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).ravel()
    _, inv = np.unique(v, return_inverse=True)
    return inv.astype(np.int64).ravel()


def _level_features(key, O_by_H, T):
    """key (T,), O_by_H: list of (T, N_OUT) outcome arrays (row r's outcome, valid for r <= T-1-H).
    Returns (T, N_PER_KEY)."""
    s = np.arange(T)
    order = np.lexsort((s, key))
    skey = key[order]
    code = skey * T + order
    start = np.searchsorted(code, key * T, "left")
    feats = []
    means = []
    count0 = None
    for H, O in zip(HORIZONS, O_by_H):
        Oc = np.where(np.arange(T)[:, None] <= T - 1 - H, O, 0.0)
        q = key * T + (s - H)
        pos = np.searchsorted(code, q, "right")
        pos = np.maximum(pos, start)  # s - H < 0 -> no matured visits
        cnt = (pos - start).astype(np.float64)
        cs = np.r_[np.zeros((1, N_OUT)), np.cumsum(Oc[order], 0)]
        ssum = cs[pos] - cs[start]
        gcs = np.r_[np.zeros((1, N_OUT)), np.cumsum(Oc, 0)]
        gn = np.clip(s - H + 1, 0, None).astype(np.float64)
        gsum = gcs[np.clip(s - H + 1, 0, None)]
        g = np.where(gn[:, None] > 0, gsum / np.maximum(gn, 1)[:, None], 0.0)
        means.append((ssum + LAM * g) / (cnt[:, None] + LAM))
        if count0 is None:
            count0 = cnt
    # previous visit of the same key
    prev = np.full(T, -1, np.int64)
    same = np.r_[False, skey[1:] == skey[:-1]]
    prev_sorted = np.r_[-1, order[:-1]]
    prev[order] = np.where(same, prev_sorted, -1)
    gap = np.where(prev >= 0, s - prev, GAP_CAP).astype(np.float64)
    feats.append(np.log1p(count0)[:, None])
    M = np.stack(means, 1)  # (T, nH, N_OUT)
    feats.append(M.transpose(0, 2, 1).reshape(T, -1))  # outcome-major: m0 H50,H150,H500, m1 ..., nev ...
    feats.append(np.log1p(gap)[:, None])
    return np.concatenate(feats, 1)


def seq_features(x, w, b):
    """x (T, 112) one sequence -> (T, N_FEAT) float64 cache features (causal)."""
    x = np.asarray(x, np.float32)
    T = len(x)
    m0, m1, ev0 = decode_moves(x, w, b)
    M0, M1, E0 = np.cumsum(m0), np.cumsum(m1), np.cumsum(ev0.astype(np.float64))
    P = np.stack([M0, M1, E0], 1)
    O_by_H = []
    for H in HORIZONS:
        O = np.zeros((T, N_OUT))
        O[:T - H] = P[H:] - P[:T - H]
        O_by_H.append(O)
    fine = _key_ids(np.c_[x[:, I0P], x[:, I0DP]])
    coarse = _key_ids(x[:, I0DP])
    return np.concatenate([_level_features(fine, O_by_H, T), _level_features(coarse, O_by_H, T)], 1)
