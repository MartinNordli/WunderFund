"""How much of the vault-vs-search score gap is explained by covariate shift (no vault labels, no mask)?

Vault rows differ from train in unit-group mix and in book activity. Reweight the train set-A rows of
10_refpreds.py (with their labels and reference predictions) so that the joint distribution of
(predicted unit group of the sequence, decile of i0 price-change count over the last 1000 steps) matches
the vault's required rows, and recompute global WP. Vault unit group per sequence is predicted from
full-sequence feature summaries (explorer's seqsum_*.npy, classifier CV accuracy 0.9995).
Outputs $WF_RUN_DIR/vault_shift.json.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
REPO = os.environ.get("WF_REPO", ".")
R = f"{OUT}/ref"
t_ = time.time()
meta = json.load(open(f"{R}/meta.json")); L = meta["L"]
SM = np.load(f"{R}/seqmeta.npy"); nS = len(SM)
AT = np.load(f"{R}/attr.npy")
isA = np.repeat(SM[:, 3] == 0, L)
EDGES = np.quantile(AT[isA, 7], np.linspace(0.1, 0.9, 9))
EDGES = np.unique(EDGES)
NB = len(EDGES) + 1


def act_hist(i):
    x = np.asarray(np.load(f"{D}/vault_X.npy", mmap_mode="r")[i])
    pch = np.r_[False, np.any(x[1:, 0:22] != x[:-1, 0:22], 1)]
    cs = np.cumsum(pch)
    a = (cs - np.r_[np.zeros(1000), cs[:-1000]])[99:]
    eq = np.all(x[99:, 0:22] == x[99:, 52:74], 1)
    b = np.searchsorted(EDGES, a, side="right")
    return np.bincount(b * 2 + eq, minlength=NB * 2)


if __name__ == "__main__":
    with Pool(4) as p:
        H = np.stack(p.map(act_hist, range(1873), chunksize=8)).astype(float)
    print("hist", time.time() - t_, flush=True)
    import lightgbm as lgb
    units = np.load(f"{REPO}/runs/explore/train_units.npy")
    UL = np.array([0.12543, 0.24133, 0.46854, 0.65687])
    g_tr = np.abs(np.round(units, 5)[:, None] - UL[None]).argmin(1)
    Str = np.load(f"{REPO}/runs/explore/seqsum_train.npy"); tri = np.load(f"{REPO}/runs/explore/seqsum_train_idx.npy")
    Sva = np.load(f"{REPO}/runs/explore/seqsum_vault.npy")
    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, colsample_bytree=0.5, n_jobs=4, verbose=-1)
    clf.fit(Str, g_tr[tri])
    gv = clf.predict(Sva)
    res = {"vault_pred_unit_mix": np.bincount(gv, minlength=4).tolist(), "activity_edges": EDGES.tolist()}
    # vault joint distribution over (group, activity bin, eq)
    Pv = np.zeros((4, NB, 2))
    for g in range(4):
        Pv[g] = H[gv == g].sum(0).reshape(NB, 2)
    Pv /= Pv.sum()
    # A-row distribution
    Y = np.load(f"{R}/y.npy").astype(np.float64)
    g_row = np.repeat(SM[:, 2].astype(int), L)
    b_row = np.searchsorted(EDGES, AT[:, 7], side="right")
    e_row = AT[:, 3].astype(int)
    Pa = np.zeros((4, NB, 2))
    np.add.at(Pa, (g_row[isA], b_row[isA], e_row[isA]), 1)
    Pa /= Pa.sum()
    res["activity_bin_share_vault"] = Pv.sum((0, 2)).round(4).tolist()
    res["activity_bin_share_trainA"] = Pa.sum((0, 2)).round(4).tolist()
    res["eq_share_vault"] = float(Pv[:, :, 1].sum()); res["eq_share_trainA"] = float(Pa[:, :, 1].sum())

    def wp1(y, p, w):
        y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); w = w * np.abs(y)
        W = w.sum(); my = (w * y).sum() / W; mp = (w * p).sum() / W
        return float((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))

    def ratio(P1, P0, idx):
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(P0 > 0, P1 / P0, 0.0)
        return r[idx]
    W = {"none": np.ones(isA.sum()),
         "unit": ratio(Pv.sum((1, 2)), Pa.sum((1, 2)), (g_row[isA],)),
         "activity": ratio(Pv.sum((0, 2)), Pa.sum((0, 2)), (b_row[isA],)),
         "unit_x_activity": ratio(Pv.sum(2), Pa.sum(2), (g_row[isA], b_row[isA])),
         "unit_x_activity_x_eq": ratio(Pv, Pa, (g_row[isA], b_row[isA], e_row[isA]))}
    out = {}
    for k in ("lgb_w", "ridge_w", "lgb_mse"):
        P = np.load(f"{R}/{k}.npy").astype(np.float64)[isA]
        out[k] = {nm: round(float(np.mean([wp1(Y[isA, j], P[:, j], w) for j in range(2)])), 4) for nm, w in W.items()}
    res["S_reweighted_to_vault"] = out
    res["implied_gru_vault_allrows_estimate"] = {nm: round(0.4166 * out["lgb_w"][nm] / out["lgb_w"]["none"], 4) for nm in W}
    json.dump(res, open(f"{OUT}/vault_shift.json", "w"), indent=1)
    print(json.dumps(res, indent=1)); print("elapsed", time.time() - t_)
