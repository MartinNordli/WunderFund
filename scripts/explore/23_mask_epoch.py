"""Is the vault is_scored mask organised by i0 price epochs (where targets are constant), and does it select
rows with different baseline-GRU predictions? (analysis only, decision D4; no vault labels used)

1. Lag-k agreement of the mask: corr(m[s], m[s+k]) for pairs inside the same i0 price epoch vs pairs that
   straddle >= 1 price change, k = 1..30. If selection depended on an epoch-level quantity (e.g. the target),
   within-epoch pairs would be much more alike than straddling pairs at the same k.
2. Baseline GRU (runs/baseline-gru-v2-s0/preds/vault.npy) predictions on scored vs unscored rows: within-
   sequence standardised differences of p0, p1, cost (p0+p1)/2, direction (p0-p1)/2 and |direction|.
Outputs $WF_RUN_DIR/mask_epoch.json.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
REPO = os.environ.get("WF_REPO", ".")
PRED = f"{REPO}/runs/baseline-gru-v2-s0/preds/vault.npy"
t_ = time.time()
K = list(range(1, 31))


def one(i):
    X = np.load(f"{D}/vault_X.npy", mmap_mode="r"); M = np.load(f"{D}/vault_mask.npy", mmap_mode="r")
    P = np.load(PRED, mmap_mode="r")
    x = np.asarray(X[i, :, 0:22]); m = np.asarray(M[i])[99:].astype(np.float64)
    pch = np.r_[False, np.any(x[1:] != x[:-1], 1)]
    ep = np.cumsum(pch)[99:]
    acc = {}
    for k in K:
        same = ep[k:] == ep[:-k]
        a, b = m[:-k], m[k:]
        for nm, sel in (("same", same), ("cross", ~same)):
            acc[f"{nm}{k}"] = np.array([sel.sum(), (a * sel).sum(), (b * sel).sum(), (a * b * sel).sum(), (a * a * sel).sum(), (b * b * sel).sum()])
    p = np.asarray(P[i, 99:]).astype(np.float64)
    q = {"p0": p[:, 0], "p1": p[:, 1], "cost": (p[:, 0] + p[:, 1]) / 2, "dir": (p[:, 0] - p[:, 1]) / 2, "absdir": np.abs(p[:, 0] - p[:, 1]) / 2,
         "absp0": np.abs(p[:, 0])}
    mb = m > 0
    smd = {k: ((v[mb].mean() - v.mean()) / (v.std() + 1e-9)) if mb.sum() else 0.0 for k, v in q.items()}
    raw = {k: (v[mb].sum(), v.sum()) for k, v in q.items()}
    return acc, smd, raw, mb.sum(), len(mb)


def corr(s):
    n, sa, sb, sab, saa, sbb = s
    ma, mb = sa / n, sb / n
    return (sab / n - ma * mb) / np.sqrt((saa / n - ma ** 2) * (sbb / n - mb ** 2))


if __name__ == "__main__":
    with Pool(4) as p:
        outs = p.map(one, range(1873), chunksize=8)
    res = {"lag_corr": {}}
    for k in K:
        s = sum(o[0][f"same{k}"] for o in outs); c = sum(o[0][f"cross{k}"] for o in outs)
        res["lag_corr"][k] = {"same_epoch": round(float(corr(s)), 4), "cross_epoch": round(float(corr(c)), 4),
                              "share_pairs_same": round(float(s[0] / (s[0] + c[0])), 3)}
    w = np.array([o[3] for o in outs], float)
    res["gru_smd_scored_minus_all_in_seq_sd"] = {k: round(float(np.sum(w * np.array([o[1][k] for o in outs])) / w.sum()), 4) for k in outs[0][1]}
    NS = sum(o[3] for o in outs); N = sum(o[4] for o in outs)
    res["gru_mean_scored_vs_all"] = {k: [round(float(sum(o[2][k][0] for o in outs) / NS), 4), round(float(sum(o[2][k][1] for o in outs) / N), 4)] for k in outs[0][2]}
    json.dump(res, open(f"{OUT}/mask_epoch.json", "w"), indent=1)
    print(json.dumps(res, indent=1)); print("elapsed", time.time() - t_)
