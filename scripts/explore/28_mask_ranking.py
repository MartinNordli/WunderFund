"""Does the emulated is_scored mask change comparisons between predictors? (train labels only)

Rows: the baseline GRU's 256 held-out train sequences (gru_val_idx.npy), required rows. Emulated mask weights g
from 26_mask_emulate.py (A: raw features, B: + GRU preds), used as soft weights (expected Bernoulli mask).
Reference predictors (measurement instruments, not candidates), ridge on [x, x-x[-10], x-x[-99], i0 price-change
counts over 100/1000 steps], fit on 300 other train sequences (folds 1-4, row stride 10):
  ridge_u (unweighted, clip(t)), ridge_w (weight |clip t|); plus the GRU and a 50/50 blend of GRU and ridge_w.
Also two post-processing probes on the GRU: global scale x1.5 and per-sequence-demeaned predictions.
Reports WP all rows vs soft-mask A/B and paired differences with sequence-bootstrap SE.
Outputs $WF_RUN_DIR/mask_ranking.json.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
t_ = time.time()
VAL = np.load(f"{OUT}/gru_val_idx.npy")
folds = np.load(f"{D}/train_folds.npy")
rng = np.random.default_rng(28)
FIT = np.sort(rng.choice(np.setdiff1d(np.where(folds >= 1)[0], VAL), 300, replace=False))


def feats(x):
    x = x.astype(np.float32)
    l10 = np.vstack([np.repeat(x[:1], 10, 0), x[:-10]]); l99 = np.vstack([np.repeat(x[:1], 99, 0), x[:-99]])
    pch = np.r_[False, np.any(x[1:, 0:22] != x[:-1, 0:22], 1)].astype(np.float32); cs = np.cumsum(pch)
    r100 = cs - np.r_[np.zeros(100, np.float32), cs[:-100]]; r1000 = cs - np.r_[np.zeros(1000, np.float32), cs[:-1000]]
    return np.hstack([x, x - l10, x - l99, r100[:, None], r1000[:, None]])


def load_fit(i):
    X = np.load(f"{D}/train_X.npy", mmap_mode="r"); Y = np.load(f"{D}/train_y.npy", mmap_mode="r")
    return feats(np.asarray(X[i]))[99::10], np.asarray(Y[i, 99::10], dtype=np.float32)


W = {}


def pred(i):
    X = np.load(f"{D}/train_X.npy", mmap_mode="r")
    F = feats(np.asarray(X[i]))[99:].astype(np.float64)
    return {k: (F @ w[:-1] + w[-1]).astype(np.float32) for k, w in W.items()}


def wp_w(y, p, extra):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); w = np.abs(y) * extra
    my = np.sum(w * y) / w.sum(); mp = np.sum(w * p) / w.sum()
    return np.sum(w * (y - my) * (p - mp)) / np.sqrt(np.sum(w * (y - my) ** 2) * np.sum(w * (p - mp) ** 2))


def S(Y, P, e):
    return float(np.mean([wp_w(Y[:, j], P[:, j], e) for j in range(2)]))


if __name__ == "__main__":
    with Pool(4) as pool:
        parts = pool.map(load_fit, FIT, chunksize=4)
    F = np.vstack([a for a, _ in parts]).astype(np.float64); Yf = np.clip(np.vstack([b for _, b in parts]).astype(np.float64), -2, 2)
    mu, sd = F.mean(0), F.std(0) + 1e-6; Fs = (F - mu) / sd; A1 = np.c_[Fs, np.ones(len(Fs))]
    for nm in ("ridge_u", "ridge_w"):
        ws = []
        for j in range(2):
            sw = np.ones(len(A1)) if nm == "ridge_u" else np.abs(Yf[:, j]) / np.abs(Yf[:, j]).mean()
            R = 1e-2 * len(A1) * np.eye(A1.shape[1]); R[-1, -1] = 0
            b = np.linalg.solve(A1.T @ (A1 * sw[:, None]) + R, A1.T @ (sw * Yf[:, j]))
            ws.append(np.r_[b[:-1] / sd, b[-1] - (mu / sd) @ b[:-1]])
        W[nm] = np.stack(ws, 1)
    del F, Fs, A1
    print("fit", time.time() - t_, flush=True)
    with Pool(4) as pool:
        outs = pool.map(pred, VAL, chunksize=4)
    L = 19901
    Ytr = np.load(f"{D}/train_y.npy", mmap_mode="r")
    Y = np.vstack([np.asarray(Ytr[i, 99:]) for i in VAL]).astype(np.float64)
    G = np.load(f"{OUT}/gru_val_preds.npy")[:, 99:].reshape(-1, 2).astype(np.float64)
    gm = np.load(f"{OUT}/mask_g_trainval.npy").astype(np.float64)
    P = {"gru": G}
    for k in W:
        P[k] = np.vstack([o[k] for o in outs]).astype(np.float64)
    P["blend_gru_ridge_w"] = 0.5 * (G / G.std(0)) + 0.5 * (P["ridge_w"] / P["ridge_w"].std(0))
    P["gru_x1.5"] = 1.5 * G
    sid = np.repeat(np.arange(len(VAL)), L)
    seqmean = np.stack([np.bincount(sid, weights=G[:, j]) / L for j in range(2)], 1)
    P["gru_seq_demeaned"] = G - seqmean[sid]
    E = {"all": np.ones(len(Y)), "maskA": gm[:, 0], "maskB": gm[:, 1]}
    res = {"wp": {k: {e: round(S(Y, p, ev), 4) for e, ev in E.items()} for k, p in P.items()}}
    print(json.dumps(res, indent=0), flush=True)
    pairs = [("ridge_w", "ridge_u"), ("gru", "ridge_w"), ("blend_gru_ridge_w", "gru"), ("gru_seq_demeaned", "gru"), ("gru_x1.5", "gru")]
    B = 100; n = len(VAL)
    res["paired_diff"] = {}
    for a, b in pairs:
        out = {}
        for e, ev in E.items():
            ds = []
            for s in range(B):
                pick = np.random.default_rng(2000 + s).integers(0, n, n)
                rows = (pick[:, None] * L + np.arange(L)[None]).ravel()
                ds.append(S(Y[rows], P[a][rows], ev[rows]) - S(Y[rows], P[b][rows], ev[rows]))
            out[e] = [round(S(Y, P[a], ev) - S(Y, P[b], ev), 4), round(float(np.std(ds)), 4)]
        res["paired_diff"][f"{a} - {b}"] = out
        print(a, b, out, time.time() - t_, flush=True)
    json.dump(res, open(f"{OUT}/mask_ranking.json", "w"), indent=1)
    print("elapsed", time.time() - t_)
