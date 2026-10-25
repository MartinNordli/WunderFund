"""sig-4 zero-cost precheck: does a deconvolved a2/a3 driver add information?

Train split only. Rows 99+ of the 256 internal-validation train sequences (first 256 of fold 0; the
sequences the baseline GRU runs/baseline-gru-v2-s0 never trained on, preds in runs/anomaly/).
AR(1) constants are fitted on the remaining train sequences.

Driver z = (x_t - lam x_{t-1}) / (1 - lam), then a light causal EMA smoother with weight alpha
(alpha = 1: no smoothing). Compared against the raw level x and the innovation e.

Reported: pooled and within-sequence-demeaned Pearson with |t| (= mean of |clip t0|, |clip t1|), with the
GRU's |residual| and signed residual, and the incremental R^2 over [1, a2, a3] (pooled OLS).
Output: $WF_RUN_DIR/logs/precheck.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from src.data import load_split  # noqa: E402
from src.features import fit_ar1  # noqa: E402
from src.main import split_indices  # noqa: E402

ANOM = os.path.join(os.environ.get("WF_REPO", "/cluster/home/martnal/WunderFund"), "runs", "anomaly")
OUT = os.path.join(os.environ["WF_RUN_DIR"], "logs", "precheck.json")
COLS = {"a2": 106, "a3": 107}
ALPHAS = [1.0, 0.3, 0.1, 0.03]


def ema(z, alpha):
    if alpha >= 1.0:
        return z
    out = np.empty_like(z)
    s = z[:, 0].copy()
    out[:, 0] = s
    for t in range(1, z.shape[1]):
        s = s + alpha * (z[:, t] - s)
        out[:, t] = s
    return out


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def demean(a):
    return a - a.mean(1, keepdims=True)


def r2(F, y):
    A = np.column_stack([np.ones(len(y)), *F])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ beta
    return 1 - res.var() / y.var()


def main():
    tr = load_split("train")
    tr_idx, val = split_indices({"seed": 2, "val_seqs": 256}, tr["folds"])
    gidx = np.load(f"{ANOM}/gru_val_idx.npy")
    assert np.array_equal(np.sort(val), gidx), "GRU held-out idx != internal val"
    P = np.load(f"{ANOM}/gru_val_preds.npy", mmap_mode="r")
    k = fit_ar1(tr["X"], tr_idx, n_seqs=512, seed=0)
    X = np.asarray(tr["X"][gidx]).astype(np.float64)
    Y = np.clip(np.asarray(tr["y"][gidx]).astype(np.float64), -2, 2)
    Pr = np.asarray(P).astype(np.float64)
    S = slice(99, None)
    abs_t = (np.abs(Y[..., 0]) + np.abs(Y[..., 1])) / 2
    res = Y - Pr
    abs_r = (np.abs(res[..., 0]) + np.abs(res[..., 1])) / 2
    tgts = {"abs_t": abs_t, "abs_resid": abs_r, "resid_t0": res[..., 0], "resid_t1": res[..., 1],
            "t0": Y[..., 0]}
    out = {"n_seqs": len(gidx), "ar1": {}, "corr": {}, "incr_r2": {}}
    feats = {}
    for nm, j in COLS.items():
        lam, c, sig = float(k["phi"][j]), float(k["c"][j]), float(k["sigma"][j])
        out["ar1"][nm] = {"lambda": lam, "c": c, "sigma": sig}
        x = X[..., j]
        prev = np.concatenate([x[:, :1], x[:, :-1]], 1)
        feats[f"{nm}_level"] = x
        e = np.clip((x - lam * prev - c) / sig, -5, 5)
        feats[f"{nm}_innov"] = e
        feats[f"{nm}_abs_innov"] = np.abs(e)
        z = (x - lam * prev) / (1 - lam)
        for a in ALPHAS:
            zs = ema(z, a)
            feats[f"{nm}_driver_a{a}"] = zs
            feats[f"{nm}_driver_minus_level_a{a}"] = zs - x
    for fn, f in feats.items():
        out["corr"][fn] = {}
        for tn, t in tgts.items():
            out["corr"][fn][tn] = {"pooled": round(corr(f[:, S].ravel(), t[:, S].ravel()), 4),
                                   "within": round(corr(demean(f[:, S]).ravel(), demean(t[:, S]).ravel()), 4)}
    base = [feats["a2_level"][:, S].ravel(), feats["a3_level"][:, S].ravel()]
    for tn in ("abs_t", "abs_resid", "resid_t0", "resid_t1"):
        t = tgts[tn][:, S].ravel()
        r0 = r2(base, t)
        d = {"base_a2_a3_levels": round(r0, 5)}
        for a in ALPHAS:
            F = base + [feats[f"a2_driver_a{a}"][:, S].ravel(), feats[f"a3_driver_a{a}"][:, S].ravel()]
            d[f"+drivers_a{a}"] = round(r2(F, t) - r0, 5)
        F = base + [feats["a2_abs_innov"][:, S].ravel(), feats["a3_abs_innov"][:, S].ravel()]
        d["+abs_innov"] = round(r2(F, t) - r0, 5)
        out["incr_r2"][tn] = d
        print(tn, d, flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
    for fn in out["corr"]:
        print(fn, {t: v["pooled"] for t, v in out["corr"][fn].items()},
              "within", {t: v["within"] for t, v in out["corr"][fn].items()}, flush=True)
    print(json.dumps(out["ar1"]))


if __name__ == "__main__":
    main()
