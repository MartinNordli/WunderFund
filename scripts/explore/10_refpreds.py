"""Anomaly-hunter reference predictions on train-split sequences (no search/vault labels).

Causal reference predictors, fit on train folds 2-4 (450 seqs, row stride 10):
  ridge_raw : ridge on raw t                     (features [x, x-x[-10], x-x[-99], i0 price-change counts 100/1000])
  ridge_clip: ridge on clip(t, +-2)
  ridge_w   : ridge on clip(t) with sample weight |clip(t)|  (= the metric's weights)
  lgb_mse   : LightGBM on clip(t), unweighted
  lgb_w     : LightGBM on clip(t), weight |clip(t)|
Predicted on every required row of 500 fold-0 sequences (set A, evaluation) and 250 fold-1 sequences
(set B, used to fit post-hoc calibrations). Saves compact per-row arrays plus row attributes to
$WF_RUN_DIR/ref/ for scripts 11_*.py. These predictors are measurement instruments, not candidates.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
REPO = os.environ.get("WF_REPO", ".")
os.makedirs(f"{OUT}/ref", exist_ok=True)
t_ = time.time()
folds = np.load(f"{D}/train_folds.npy")
units = np.load(f"{REPO}/runs/explore/train_units.npy")
UL = np.array([0.12543, 0.24133, 0.46854, 0.65687])
grp = np.abs(np.round(units, 5)[:, None] - UL[None]).argmin(1)
rng = np.random.default_rng(10)
fit_idx = np.sort(rng.choice(np.where(folds >= 2)[0], 450, replace=False))
A_idx = np.sort(rng.choice(np.where(folds == 0)[0], 500, replace=False))
B_idx = np.sort(rng.choice(np.where(folds == 1)[0], 250, replace=False))
SENT = -5.1993


def feats(x):
    x = x.astype(np.float32)
    l10 = np.vstack([np.repeat(x[:1], 10, 0), x[:-10]])
    l99 = np.vstack([np.repeat(x[:1], 99, 0), x[:-99]])
    pch = np.r_[False, np.any(x[1:, 0:22] != x[:-1, 0:22], 1)].astype(np.float32)
    cs = np.cumsum(pch)
    r100 = cs - np.r_[np.zeros(100, np.float32), cs[:-100]]
    r1000 = cs - np.r_[np.zeros(1000, np.float32), cs[:-1000]]
    return np.hstack([x, x - l10, x - l99, r100[:, None], r1000[:, None]]), pch, cs


def load_fit(i):
    X = np.load(f"{D}/train_X.npy", mmap_mode="r"); Y = np.load(f"{D}/train_y.npy", mmap_mode="r")
    F = feats(np.asarray(X[i]))[0][99::10]
    return F, np.asarray(Y[i, 99::10], dtype=np.float32)


G = {}


def init(W, boosters):
    import lightgbm as lgb
    G["W"] = W
    G["B"] = {k: lgb.Booster(model_str=s) for k, s in boosters.items()}


def pred_seq(i):
    X = np.load(f"{D}/train_X.npy", mmap_mode="r"); Y = np.load(f"{D}/train_y.npy", mmap_mode="r")
    x = np.asarray(X[i])
    F, pch, cs = feats(x)
    F = F[99:]
    y = np.asarray(Y[i, 99:], dtype=np.float32)
    out = {"y": y}
    Fd = F.astype(np.float64)
    for k, w in G["W"].items():
        out[k] = (Fd @ w[:-1] + w[-1]).astype(np.float32)
    for k in ("lgb_mse", "lgb_w"):
        out[k] = np.stack([G["B"][f"{k}_{j}"].predict(F, num_threads=1) for j in range(2)], 1).astype(np.float32)
    xs = x[99:]
    xp = x[98:-1]
    attr = np.zeros((len(xs), 8), np.int16)
    attr[:, 0] = pch[99:]                                              # i0 book price vector changed this step
    attr[:, 1] = np.any(xs[:, 52:74] != xp[:, 52:74], 1)               # i1 price vector changed
    attr[:, 2] = np.any(xs[:, 44:52] != xp[:, 44:52], 1)               # i0 trade group (dp/dv) changed
    attr[:, 3] = np.all(xs[:, 0:22] == xs[:, 52:74], 1)                # i0 price vector == i1 price vector
    attr[:, 4] = np.abs(xs[:, 111] - SENT) < 1e-3                      # a7 sentinel
    attr[:, 5] = np.abs(xs[:, 109] - SENT) < 1e-3                      # a5 sentinel
    attr[:, 6] = (cs[99:] - np.r_[np.zeros(100), cs[:-100]][99:])      # i0 price changes in last 100 steps
    attr[:, 7] = (cs[99:] - np.r_[np.zeros(1000), cs[:-1000]][99:])    # ... last 1000 steps
    out["attr"] = attr
    return out


if __name__ == "__main__":
    with Pool(4) as p:
        parts = p.map(load_fit, fit_idx, chunksize=4)
    F = np.vstack([a for a, _ in parts]); Yf = np.vstack([b for _, b in parts]).astype(np.float64)
    print("fit rows", F.shape, time.time() - t_, flush=True)
    Fd = F.astype(np.float64)
    mu, sd = Fd.mean(0), Fd.std(0) + 1e-6
    Fs = (Fd - mu) / sd
    A1 = np.c_[Fs, np.ones(len(Fs))]
    W = {}
    for name, tgt, wt in [("ridge_raw", Yf, None), ("ridge_clip", np.clip(Yf, -2, 2), None),
                          ("ridge_w", np.clip(Yf, -2, 2), np.abs(np.clip(Yf, -2, 2)))]:
        ws = []
        for j in range(2):
            sw = np.ones(len(A1)) if wt is None else wt[:, j] / wt[:, j].mean()
            R = 1e-2 * len(A1) * np.eye(A1.shape[1]); R[-1, -1] = 0
            b = np.linalg.solve(A1.T @ (A1 * sw[:, None]) + R, A1.T @ (sw * tgt[:, j]))
            ws.append(np.r_[b[:-1] / sd, b[-1] - (mu / sd) @ b[:-1]])
        W[name] = np.stack(ws, 1)
    print("ridge done", time.time() - t_, flush=True)
    import lightgbm as lgb
    boosters = {}
    Yc = np.clip(Yf, -2, 2)
    for name in ("lgb_mse", "lgb_w"):
        for j in range(2):
            ds = lgb.Dataset(F, Yc[:, j], weight=None if name == "lgb_mse" else np.abs(Yc[:, j]) + 1e-6, free_raw_data=False)
            bst = lgb.train(dict(objective="regression", learning_rate=0.08, num_leaves=63, min_data_in_leaf=200,
                                 feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, num_threads=4, verbose=-1),
                            ds, num_boost_round=200)
            boosters[f"{name}_{j}"] = bst.model_to_string()
            print("lgb", name, j, time.time() - t_, flush=True)
    del F, Fd, Fs, A1
    import pickle
    pickle.dump((W, boosters), open(f"{OUT}/ref/models.pkl", "wb"))
    ev = np.r_[A_idx, B_idx]
    # spawn, not fork: forking after LightGBM/OpenMP use in the parent can deadlock the children
    import multiprocessing as mp
    outs = []
    with mp.get_context("spawn").Pool(4, initializer=init, initargs=(W, boosters)) as p:
        for j, o in enumerate(p.imap(pred_seq, ev, chunksize=4)):
            outs.append(o)
            if j % 100 == 0:
                print("pred", j, time.time() - t_, flush=True)
    print("pred done", time.time() - t_, flush=True)
    for k in outs[0]:
        np.save(f"{OUT}/ref/{k}.npy", np.concatenate([o[k] for o in outs]))
    L = outs[0]["y"].shape[0]
    np.save(f"{OUT}/ref/seqmeta.npy", np.stack([ev, folds[ev], grp[ev], np.r_[np.zeros(len(A_idx)), np.ones(len(B_idx))]], 1))
    json.dump({"L": int(L), "nA": len(A_idx), "nB": len(B_idx), "fit_idx": fit_idx.tolist(),
               "attr_cols": ["i0_pchg", "i1_pchg", "i0_trade_chg", "i0_eq_i1_prices", "a7_sent", "a5_sent", "i0_pchg_last100", "i0_pchg_last1000"],
               "pred_keys": [k for k in outs[0] if k not in ("y", "attr")]}, open(f"{OUT}/ref/meta.json", "w"))
    print("saved", time.time() - t_)
