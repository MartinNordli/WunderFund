"""Extra decomposition for probe-lagcal: intercept-only vs affine recalibration, half-lives 200/500/1000,
N0 in (300, 1000, 3000), and lag sensitivity (L = 200 vs 50 vs 1000) for the hl500/N0=1000 affine map.
Same data/metric as lagcal.py. Writes runs/probe-lagcal/result_extra.json."""
import json
from pathlib import Path

import numpy as np

REPO = Path("/cluster/home/martnal/WunderFund")
OUT = REPO / "runs" / "probe-lagcal"
R0, T = 99, 20000
UNITS = (0.12543, 0.24133, 0.46854, 0.65687)

folds = np.load(REPO / "data/dev/train_folds.npy")
val = np.arange(len(folds))[folds == 0][:256]
Y = np.clip(np.asarray(np.load(REPO / "data/dev/train_y.npy", mmap_mode="r")[val], dtype=np.float64), -2, 2)
P = np.load(REPO / "runs/cons-d7-1/stage0/parent_val.npy").astype(np.float64)
W = np.abs(Y)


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


def stats(p):
    y, p = Y[:, R0:], np.clip(p[:, R0:], -2, 2)
    w = np.abs(y)
    return np.stack([w.sum(1), (w * y).sum(1), (w * p).sum(1), (w * y * y).sum(1), (w * p * p).sum(1),
                     (w * y * p).sum(1)], -1)


def wp_from(st):
    W_, Sy, Sp, Syy, Spp, Syp = (st.sum(0)[..., j] for j in range(6))
    my, mp = Sy / W_, Sp / W_
    rho = (Syp / W_ - my * mp) / np.sqrt((Syy / W_ - my * my) * (Spp / W_ - mp * mp))
    return float(rho.mean())


w0, p0 = W[:, R0:], P[:, R0:]
wbar = w0.mean((0, 1))
mp = (w0 * p0).sum((0, 1)) / w0.sum((0, 1))
mpp = (w0 * p0 * p0).sum((0, 1)) / w0.sum((0, 1))


def ew(hl, L):
    lam = 2.0 ** (-1.0 / hl)
    x = np.stack([W, W * P, W * Y, W * P * P, W * P * Y], -1)
    x[:, :R0] = 0.0
    E = np.empty_like(x)
    acc = np.zeros(x[:, 0].shape)
    for t in range(T):
        acc = lam * acc + x[:, t]
        E[:, t] = acc
    out = np.zeros_like(E)
    out[:, L:] = (lam ** L) * E[:, :-L]
    return out


def affine(S, n0):
    k = n0 * wbar
    A11, A12, A22 = S[..., 0] + k, S[..., 1] + k * mp, S[..., 3] + k * mpp
    c1, c2 = S[..., 2] + k * mp, S[..., 4] + k * mpp
    det = A11 * A22 - A12 * A12
    return ((A22 * c1 - A12 * c2) + (A11 * c2 - A12 * c1) * P) / det


def intercept(S, n0):
    return P + (S[..., 2] - S[..., 1]) / (S[..., 0] + n0 * wbar)


def report(pred):
    st = stats(pred)
    return {"gain": wp_from(st) - base, "by_unit": [wp_from(st[units == g]) - base_u[g] for g in range(4)]}


bst = stats(P)
base = wp_from(bst)
base_u = [wp_from(bst[units == g]) for g in range(4)]
res = {"baseline": base, "baseline_by_unit": base_u, "unit_counts": np.bincount(units, minlength=4).tolist()}
for hl in (200, 500, 1000):
    S = ew(hl, 200)
    for n0 in (300, 1000, 3000):
        for name, f in (("affine", affine), ("intercept", intercept)):
            key = f"L200_hl{hl}_n0{n0}_{name}"
            res[key] = report(f(S, n0))
            print(key, res[key], flush=True)
    del S
for L in (50, 1000, 2000):
    S = ew(500, L)
    key = f"L{L}_hl500_n01000_affine"
    res[key] = report(affine(S, 1000))
    print(key, res[key], flush=True)
    del S
(OUT / "result_extra.json").write_text(json.dumps(res, indent=1))
