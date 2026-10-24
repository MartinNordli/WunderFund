"""Can t0/t1 be reconstructed from FUTURE features? (data analysis only, never a model feature)

For horizon h: regress t[s] on [x[s+h] - x[s]] (and variants) with OLS, fit on 160 train
sequences, report Pearson and clipped weighted Pearson (metric) on 80 other train sequences.
Outputs runs/explore/reconstruct.json.
"""
import json, os, time
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/explore")
t_ = time.time()
X = np.load(f"{D}/train_X.npy", mmap_mode="r")
Y = np.load(f"{D}/train_y.npy", mmap_mode="r")
rng = np.random.default_rng(2)
idx = np.sort(rng.choice(X.shape[0], 240, replace=False))
x = np.stack([np.asarray(X[i]) for i in idx]).astype(np.float32)
y = np.stack([np.asarray(Y[i]) for i in idx]).astype(np.float64)
tr, te = np.arange(160), np.arange(160, 240)
print("loaded", time.time() - t_, flush=True)

def wp(yv, p):
    yv = np.clip(yv, -2, 2); p = np.clip(p, -2, 2); w = np.abs(yv); W = w.sum()
    my, mp = (w * yv).sum() / W, (w * p).sum() / W
    return float((w * (yv - my) * (p - mp)).sum() / np.sqrt((w * (yv - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))

STEP = 4
S = np.arange(99, 20000, STEP)

def design(h, cols, mode):
    s = S[S + h < 20000]
    if mode == "diff":
        F = x[:, s + h][:, :, cols] - x[:, s][:, :, cols]
    elif mode == "fut_and_now":
        F = np.concatenate([x[:, s + h][:, :, cols], x[:, s][:, :, cols]], -1)
    return s, F

def fit_eval(F, s):
    Ftr = F[tr].reshape(-1, F.shape[-1]).astype(np.float64)
    Fte = F[te].reshape(-1, F.shape[-1]).astype(np.float64)
    Ftr = np.c_[Ftr, np.ones(len(Ftr))]; Fte = np.c_[Fte, np.ones(len(Fte))]
    out = {}
    for k in range(2):
        ytr = y[tr][:, s, k].ravel(); yte = y[te][:, s, k].ravel()
        A = Ftr.T @ Ftr + 1e-3 * np.eye(Ftr.shape[1])
        b = np.linalg.solve(A, Ftr.T @ ytr)
        p = Fte @ b
        out[f"t{k}"] = {"pearson": float(np.corrcoef(p, yte)[0, 1]), "wp": wp(yte, p)}
    return out

I0 = list(range(0, 52)); I0P = list(range(0, 22)) + list(range(44, 48)); ALL = list(range(112))
res = {"n_fit_seq": len(tr), "n_eval_seq": len(te), "row_stride": STEP}
H = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 60, 75, 100, 150, 200, 300, 500, 1000]
for nm, cols in [("i0_price_dp", I0P), ("i0_all", I0), ("all112", ALL)]:
    r = {}
    for h in H:
        s, F = design(h, cols, "diff")
        r[str(h)] = fit_eval(F, s)
    res[f"diff_{nm}"] = r
    print(nm, {h: (round(v["t0"]["pearson"], 3), round(v["t1"]["pearson"], 3)) for h, v in r.items()}, time.time() - t_, flush=True)
# future level + current level (lets the model use nonlinearity-free offsets), all features
r = {}
for h in [5, 10, 20, 50, 100, 200, 500]:
    s, F = design(h, ALL, "fut_and_now")
    r[str(h)] = fit_eval(F, s)
res["fut_and_now_all112"] = r
print("fut_and_now", {h: (round(v["t0"]["pearson"], 3), round(v["t1"]["pearson"], 3)) for h, v in r.items()}, flush=True)
# multi-horizon: diffs at several horizons jointly (piecewise path), all112
s = S[S + 1000 < 20000]
F = np.concatenate([x[:, s + h][:, :, ALL] - x[:, s][:, :, ALL] for h in [1, 5, 20, 50, 100, 200, 500, 1000]], -1)
res["multi_horizon_all112_h1-1000"] = fit_eval(F, s)
print("multi", res["multi_horizon_all112_h1-1000"], flush=True)
# baseline: causal past diffs only (sanity: how much is predictable from the past linearly)
s = S[S - 100 >= 0]
F = np.concatenate([x[:, s][:, :, ALL] - x[:, s - h][:, :, ALL] for h in [1, 5, 20, 99]] + [x[:, s][:, :, ALL]], -1)
res["causal_past_diffs_linear"] = fit_eval(F, s)
print("causal", res["causal_past_diffs_linear"], flush=True)
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(f"{OUT}/reconstruct.json", "w"), indent=1)
print("elapsed", time.time() - t_)
