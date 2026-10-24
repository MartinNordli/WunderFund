"""Nonlinear version of 03: can LightGBM recover the direction part d=(t0-t1)/2 and t0 from
current features plus FUTURE features at horizon h? Compare against current-only.
Data analysis only (uses the future), never a model feature. 160 fit / 80 eval train sequences.
Outputs runs/explore/reconstruct_nonlinear.json.
"""
import json, os, time
import numpy as np
import lightgbm as lgb

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/explore")
t_ = time.time()
X = np.load(f"{D}/train_X.npy", mmap_mode="r"); Y = np.load(f"{D}/train_y.npy", mmap_mode="r")
rng = np.random.default_rng(2)
idx = np.sort(rng.choice(X.shape[0], 240, replace=False))
x = np.stack([np.asarray(X[i]) for i in idx]).astype(np.float32)
y = np.stack([np.asarray(Y[i]) for i in idx]).astype(np.float64)
tr, te = np.arange(160), np.arange(160, 240)
S = np.arange(99, 19000, 8)

def wp(yv, p):
    yv = np.clip(yv, -2, 2); p = np.clip(p, -2, 2); w = np.abs(yv); W = w.sum()
    my, mp = (w * yv).sum() / W, (w * p).sum() / W
    return float((w * (yv - my) * (p - mp)).sum() / np.sqrt((w * (yv - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))

def run(F, nm):
    out = {}
    d = (y[:, S, 0] - y[:, S, 1]) / 2
    for tn, tg in [("d", d), ("t0", y[:, S, 0])]:
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                              subsample=0.7, subsample_freq=1, colsample_bytree=0.5, n_jobs=4, verbose=-1)
        m.fit(F[tr].reshape(-1, F.shape[-1]), tg[tr].ravel())
        p = m.predict(F[te].reshape(-1, F.shape[-1]))
        out[tn] = {"pearson": float(np.corrcoef(p, tg[te].ravel())[0, 1])}
        if tn == "t0":
            out[tn]["wp"] = wp(tg[te].ravel(), p)
    print(nm, out, time.time() - t_, flush=True)
    return out

res = {"rows_stride": 8, "n_fit": 160, "n_eval": 80}
res["current_only"] = run(x[:, S], "current")
for h in [10, 50, 200, 800]:
    F = np.concatenate([x[:, S], x[:, S + h] - x[:, S]], -1)
    res[f"current_plus_future_diff_h{h}"] = run(F, f"h{h}")
json.dump(res, open(f"{OUT}/reconstruct_nonlinear.json", "w"), indent=1)
print("elapsed", time.time() - t_)
