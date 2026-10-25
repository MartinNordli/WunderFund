"""P(is_scored) on vault rows by within-sequence decile of candidate drivers (analysis only, D4; no labels).

Drivers: baseline-GRU |dir| = |p0-p1|/2 and cost = (p0+p1)/2, a2, a3, a5, i0_dp0, i0_p4, past and FUTURE counts of
i0 / i1 price changes and i0 trade (dp/dv) changes in windows of 20 / 100 / 1000 steps. Future windows are for
analysis only (never usable at inference). Also global (not within-sequence) deciles of a3 and GRU |dir|.
Outputs $WF_RUN_DIR/mask_profiles.json.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
REPO = os.environ.get("WF_REPO", ".")
PRED = f"{REPO}/runs/baseline-gru-v2-s0/preds/vault.npy"
t_ = time.time()
NB = 10


def wsum(ev, w, future):
    cs = np.r_[0, np.cumsum(ev)]
    n = len(ev); i = np.arange(n)
    if future:   # events in (s, s+w]
        return cs[np.minimum(i + w + 1, n)] - cs[i + 1]
    return cs[i + 1] - cs[np.maximum(i + 1 - w, 0)]   # events in (s-w, s]


def drivers(i):
    X = np.load(f"{D}/vault_X.npy", mmap_mode="r"); P = np.load(PRED, mmap_mode="r")
    x = np.asarray(X[i]); p = np.asarray(P[i]).astype(np.float64)
    ch0 = np.r_[False, np.any(x[1:, 0:22] != x[:-1, 0:22], 1)]
    ch1 = np.r_[False, np.any(x[1:, 52:74] != x[:-1, 52:74], 1)]
    cht = np.r_[False, np.any(x[1:, 44:52] != x[:-1, 44:52], 1)]
    dr = {"gru_absdir": np.abs(p[:, 0] - p[:, 1]) / 2, "gru_cost": (p[:, 0] + p[:, 1]) / 2,
          "a2": x[:, 106], "a3": x[:, 107], "a5": x[:, 109], "i0_dp0": x[:, 44], "i0_p4": x[:, 4]}
    for nm, ev in (("i0p", ch0), ("i1p", ch1), ("i0trade", cht)):
        for w in (20, 100, 1000):
            dr[f"past{w}_{nm}"] = wsum(ev, w, False).astype(float)
            dr[f"fut{w}_{nm}"] = wsum(ev, w, True).astype(float)
    return {k: v[99:] for k, v in dr.items()}


def one(i):
    M = np.load(f"{D}/vault_mask.npy", mmap_mode="r"); m = np.asarray(M[i, 99:])
    dr = drivers(i)
    out = {}
    for k, v in dr.items():
        r = np.argsort(np.argsort(v + 1e-9 * np.random.default_rng(i).random(len(v)), kind="stable"))  # tie-broken ranks
        b = (r * NB) // len(v)
        out[k] = (np.bincount(b, minlength=NB), np.bincount(b, weights=m, minlength=NB))
    gl = {"a3": dr["a3"], "gru_absdir": dr["gru_absdir"]}
    return out, {k: (v[::7], m[::7]) for k, v in gl.items()}


if __name__ == "__main__":
    with Pool(4) as p:
        outs = p.map(one, range(1873), chunksize=8)
    res = {"within_seq_decile_p_scored": {}}
    for k in outs[0][0]:
        n = sum(o[0][k][0] for o in outs); s = sum(o[0][k][1] for o in outs)
        res["within_seq_decile_p_scored"][k] = (s / n).round(4).tolist()
    for k in ("a3", "gru_absdir"):
        v = np.concatenate([o[1][k][0] for o in outs]); m = np.concatenate([o[1][k][1] for o in outs])
        q = np.quantile(v, np.linspace(0, 1, NB + 1)); b = np.clip(np.searchsorted(q, v, side="right") - 1, 0, NB - 1)
        res[f"global_decile_p_scored_{k}"] = {"edges": q.round(3).tolist(), "p": [round(float(m[b == j].mean()), 4) for j in range(NB)]}
    json.dump(res, open(f"{OUT}/mask_profiles.json", "w"), indent=1)
    for k, v in res["within_seq_decile_p_scored"].items():
        print(f"{k:20s}", v)
    for k in ("a3", "gru_absdir"):
        print(k, res[f"global_decile_p_scored_{k}"])
    print("elapsed", time.time() - t_)
