"""What determines the common part c = (t0+t1)/2 (in units: ksum = k0+k1)? Train split only.

On 200 fold-0 sequences (all steps):
 1. Out-of-sample eta^2 of ksum given the exact current book state (key = i0 price vector, 22 cols; and
    i0 price vector + trade-price dp vector), within sequence: means fit on even 500-step blocks, scored on
    odd blocks (rows whose key was seen). Same for the i0 price vector at step s+H (future: diagnostic of the
    target definition only, NOT usable) and the joint key (now, s+H).
 2. Event alignment: lift of P(ksum or k0 changes at s AND i0 price vector changes at s+lag), lag -400..400.
 3. ksum distribution conditional on i0 price vector == i1 price vector, on a7 sentinel, and per unit group.
Outputs $WF_RUN_DIR/cost.json.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
REPO = os.environ.get("WF_REPO", ".")
t_ = time.time()
folds = np.load(f"{D}/train_folds.npy")
units = np.load(f"{REPO}/runs/explore/train_units.npy")
rng = np.random.default_rng(12)
idx = np.sort(rng.choice(np.where(folds == 0)[0], 200, replace=False))
HS = [0, 10, 50, 100, 200, 500, 1000]
LAGS = np.arange(-400, 401, 10)


def keyify(M):
    return np.unique(M, axis=0, return_inverse=True)[1].ravel()


def oos_eta(t, key, blk):
    fit = blk % 2 == 0
    n = key.max() + 1
    cnt = np.bincount(key[fit], minlength=n); sm = np.bincount(key[fit], weights=t[fit], minlength=n)
    ev = (~fit) & (cnt[key] > 0)
    pred = sm[key[ev]] / cnt[key[ev]]
    tt = t[ev]
    base = t[fit].mean()
    return 1 - np.sum((tt - pred) ** 2) / np.sum((tt - base) ** 2), ev.mean()


def one(i):
    X = np.load(f"{D}/train_X.npy", mmap_mode="r"); Yy = np.load(f"{D}/train_y.npy", mmap_mode="r")
    x = np.asarray(X[i]); y = np.asarray(Yy[i], dtype=np.float64)
    u = units[i]
    k0, k1 = np.round(y[:, 0] / u), np.round(y[:, 1] / u)
    ks = k0 + k1
    n = len(ks)
    blk = np.arange(n) // 500
    kp = keyify(x[:, 0:22]); kpd = keyify(np.c_[x[:, 0:22], x[:, 44:48]])
    out = {"eta_now_price": oos_eta(ks, kp, blk), "eta_now_price_dp": oos_eta(ks, kpd, blk),
           "eta_now_price_k0": oos_eta(k0, kp, blk)}
    for H in HS[1:]:
        m = n - H
        kf = keyify(x[H:, 0:22])
        out[f"eta_future{H}_price"] = oos_eta(ks[:m], kf, blk[:m])
        kj = keyify(np.c_[kp[:m], kf])
        out[f"eta_now_and_future{H}_price"] = oos_eta(ks[:m], kj, blk[:m])
    pch = np.r_[False, np.any(x[1:, 0:22] != x[:-1, 0:22], 1)]
    ksc = np.r_[False, ks[1:] != ks[:-1]]
    k0c = np.r_[False, k0[1:] != k0[:-1]]
    lift_ks, lift_k0 = [], []
    for lag in LAGS:
        if lag >= 0:
            a, b, c = ksc[:n - lag], pch[lag:], k0c[:n - lag]
        else:
            a, b, c = ksc[-lag:], pch[:n + lag], k0c[-lag:]
        lift_ks.append(np.mean(a & b) / max(a.mean() * b.mean(), 1e-12))
        lift_k0.append(np.mean(c & b) / max(c.mean() * b.mean(), 1e-12))
    out["lift_ks"] = np.array(lift_ks); out["lift_k0"] = np.array(lift_k0)
    eq = np.all(x[:, 0:22] == x[:, 52:74], 1)
    a7 = np.abs(x[:, 111] + 5.1993) < 1e-3
    out["ks_eq"] = (ks[eq].sum(), eq.sum()); out["ks_ne"] = (ks[~eq].sum(), (~eq).sum())
    out["ks_a7"] = (ks[a7].sum(), a7.sum()); out["ks_na7"] = (ks[~a7].sum(), (~a7).sum())
    out["frac_ks_change_at_price_change"] = (np.sum(ksc & pch), ksc.sum())
    out["frac_k0_change_at_price_change"] = (np.sum(k0c & pch), k0c.sum())
    out["ks_hist"] = np.bincount(np.clip(ks, -8, 8).astype(int) + 8, minlength=17)
    out["u"] = u
    return out


if __name__ == "__main__":
    with Pool(4) as p:
        outs = p.map(one, idx, chunksize=4)
    res = {"n_seq": len(idx)}
    for k in outs[0]:
        if k.startswith("eta"):
            v = np.array([o[k] for o in outs])
            res[k] = {"median_oos_r2": float(np.median(v[:, 0])), "mean_oos_r2": float(np.mean(v[:, 0])),
                      "mean_coverage": float(v[:, 1].mean())}
    res["lift_ks_change_vs_price_change_at_lag"] = {int(l): round(float(v), 3) for l, v in zip(LAGS, np.mean([o["lift_ks"] for o in outs], 0))}
    res["lift_k0_change_vs_price_change_at_lag"] = {int(l): round(float(v), 3) for l, v in zip(LAGS, np.mean([o["lift_k0"] for o in outs], 0))}
    for k in ("ks_eq", "ks_ne", "ks_a7", "ks_na7"):
        s = np.sum([o[k][0] for o in outs]); c = np.sum([o[k][1] for o in outs])
        res[f"mean_{k}"] = float(s / max(c, 1)); res[f"share_{k}"] = float(c / (len(idx) * 20000))
    for k in ("frac_ks_change_at_price_change", "frac_k0_change_at_price_change"):
        res[k] = float(np.sum([o[k][0] for o in outs]) / np.sum([o[k][1] for o in outs]))
    U = np.round([o["u"] for o in outs], 5)
    for u in np.unique(U):
        h = np.sum([o["ks_hist"] for o, uu in zip(outs, U) if uu == u], 0)
        res[f"ks_hist_unit_{u}"] = {str(v - 8): round(float(c / h.sum()), 4) for v, c in enumerate(h) if c / h.sum() > 0.003}
    json.dump(res, open(f"{OUT}/cost.json", "w"), indent=1)
    print(json.dumps(res, indent=1)); print("elapsed", time.time() - t_)
