"""How predictable is the vault is_scored mask from features? (analysis only, decision D4: rule discovery)

1. Standardised mean difference of every feature value / 1-step change between scored and unscored rows.
2. LightGBM is_scored classifier, grouped by sequence (fit on 400 vault seqs, evaluate on 300 others),
   feature sets: causal-row (x, dx, lags, since/until-last counts, sequence-so-far rates), +future
   (x[s+1]-x[s], x[s+5]-x[s], until-next counts), and per-sequence summaries only. Reports AUC,
   average precision and the best F1 threshold. Measurement only; nothing here is a submission component.
Outputs $WF_RUN_DIR/mask_classifier.json.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
t_ = time.time()
rng = np.random.default_rng(22)
perm = rng.permutation(1873)
FIT, EVA = np.sort(perm[:300]), np.sort(perm[300:500])
STRIDE = 5


def lag(a, k):
    if k > 0:
        return np.vstack([np.repeat(a[:1], k, 0), a[:-k]])
    return np.vstack([a[-k:], np.repeat(a[-1:], -k, 0)])


def cnt_since(ev):
    idx = np.where(ev)[0]; pos = np.arange(len(ev))
    j = np.searchsorted(idx, pos, side="right") - 1
    return np.where(j >= 0, pos - idx[np.clip(j, 0, None)], 5000).astype(np.float32) if len(idx) else np.full(len(ev), 5000, np.float32)


def cnt_until(ev):
    idx = np.where(ev)[0]; pos = np.arange(len(ev))
    k = np.searchsorted(idx, pos, side="left")
    return np.where(k < len(idx), idx[np.clip(k, 0, len(idx) - 1)] - pos, 5000).astype(np.float32) if len(idx) else np.full(len(ev), 5000, np.float32)


GR = [(0, 22), (22, 44), (44, 48), (48, 52), (52, 74), (74, 96), (96, 100), (100, 104)]


def build(i):
    X = np.load(f"{D}/vault_X.npy", mmap_mode="r"); M = np.load(f"{D}/vault_mask.npy", mmap_mode="r")
    x = np.asarray(X[i]).astype(np.float32); m = np.asarray(M[i])
    dx = x - lag(x, 1)
    ch = np.stack([np.any(dx[:, a:b] != 0, 1) for a, b in GR] + [dx[:, j] != 0 for j in range(104, 112)], 1)
    since = np.stack([cnt_since(ch[:, j]) for j in range(ch.shape[1])], 1)
    until = np.stack([cnt_until(ch[:, j]) for j in range(ch.shape[1])], 1)
    cs = np.cumsum(ch, 0).astype(np.float32)
    rate100 = cs - lag(cs, 100); rate1000 = cs - lag(cs, 1000)
    so_far = cs / np.arange(1, 20001, dtype=np.float32)[:, None]
    fut1 = lag(x, -1) - x; fut5 = lag(x, -5) - x
    seqrate = ch[99:].mean(0, dtype=np.float32)[None].repeat(20000, 0)
    causal = np.hstack([x, dx, x - lag(x, 10), ch.astype(np.float32), lag(ch.astype(np.float32), 1), since, rate100, rate1000, so_far])
    future = np.hstack([fut1, fut5, until, lag(ch.astype(np.float32), -1)])
    r = slice(99, 20000, STRIDE)
    return causal[r], future[r], seqrate[r], m[r], np.full(len(m[r]), i)


def smd(i):
    X = np.load(f"{D}/vault_X.npy", mmap_mode="r"); M = np.load(f"{D}/vault_mask.npy", mmap_mode="r")
    x = np.asarray(X[i]).astype(np.float64)[99:]; m = np.asarray(M[i])[99:]
    d = np.diff(np.asarray(X[i]).astype(np.float64)[98:], axis=0)
    # within-sequence: scored mean minus seq mean, in seq std units
    out = []
    for a in (x, np.abs(d)):
        sd = a.std(0) + 1e-9
        out.append(((a[m].mean(0) - a.mean(0)) / sd) if m.sum() else np.zeros(a.shape[1]))
    return np.stack(out), m.sum()


if __name__ == "__main__":
    with Pool(4) as p:
        S = p.map(smd, range(1873), chunksize=8)
    W = np.array([s[1] for s in S], float)
    SM = np.einsum("i,ijk->jk", W, np.stack([s[0] for s in S])) / W.sum()
    names = json.load(open(f"{D}/meta.json"))["features"]
    res = {"smd_value_top": sorted([(names[j], round(float(SM[0, j]), 3)) for j in range(112)], key=lambda t: -abs(t[1]))[:20],
           "smd_absdiff_top": sorted([(names[j], round(float(SM[1, j]), 3)) for j in range(112)], key=lambda t: -abs(t[1]))[:20]}
    print(json.dumps(res, indent=0), flush=True)
    with Pool(4) as p:
        parts = p.map(build, np.r_[FIT, EVA], chunksize=4)
    C = np.vstack([q[0] for q in parts]); F = np.vstack([q[1] for q in parts]); SR = np.vstack([q[2] for q in parts])
    y = np.concatenate([q[3] for q in parts]); sid = np.concatenate([q[4] for q in parts])
    del parts
    print("built", C.shape, F.shape, time.time() - t_, flush=True)
    isf = np.isin(sid, FIT)
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
    sets = {"seq_rates_only": SR, "causal": np.hstack([C, SR]), "causal+future": np.hstack([C, F, SR])}
    res["classifier"] = {}
    for nm, Z in sets.items():
        clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=200, colsample_bytree=0.5,
                                 subsample=0.7, subsample_freq=1, n_jobs=4, verbose=-1)
        clf.fit(Z[isf], y[isf])
        pr = clf.predict_proba(Z[~isf])[:, 1]
        P, R, T = precision_recall_curve(y[~isf], pr)
        f1 = 2 * P * R / (P + R + 1e-12); k = int(np.argmax(f1))
        # precision/recall at the threshold that keeps the base share
        thr = np.quantile(pr, 1 - y[~isf].mean())
        sel = pr >= thr
        imp = clf.booster_.feature_importance("gain"); top = np.argsort(-imp)[:15]
        res["classifier"][nm] = {"auc": round(float(roc_auc_score(y[~isf], pr)), 4), "ap": round(float(average_precision_score(y[~isf], pr)), 4),
                                 "base": round(float(y[~isf].mean()), 4), "best_f1": round(float(f1[k]), 4), "P_at_best": round(float(P[k]), 4),
                                 "R_at_best": round(float(R[k]), 4),
                                 "P=R_at_base_share": round(float(y[~isf][sel].mean()), 4),
                                 "top_feat_idx": top.tolist(), "top_gain_share": (imp[top] / imp.sum()).round(3).tolist()}
        print(nm, res["classifier"][nm], time.time() - t_, flush=True)
    # names of feature columns (for interpretation)
    cn = names + [f"d_{n}" for n in names] + [f"d10_{n}" for n in names]
    gnames = ["i0_p", "i0_v", "i0_dp", "i0_dv", "i1_p", "i1_v", "i1_dp", "i1_dv"] + [f"a{j}" for j in range(8)]
    cn += [f"ch_{g}" for g in gnames] + [f"ch_lag1_{g}" for g in gnames] + [f"since_{g}" for g in gnames] + [f"r100_{g}" for g in gnames] + [f"r1000_{g}" for g in gnames] + [f"sofar_{g}" for g in gnames]
    fn = [f"fut1_{n}" for n in names] + [f"fut5_{n}" for n in names] + [f"until_{g}" for g in gnames] + [f"ch_next_{g}" for g in gnames]
    sn = [f"seqrate_{g}" for g in gnames]
    allnames = {"seq_rates_only": sn, "causal": cn + sn, "causal+future": cn + fn + sn}
    for nm in sets:
        res["classifier"][nm]["top_feat"] = [allnames[nm][j] for j in res["classifier"][nm]["top_feat_idx"]]
    json.dump(res, open(f"{OUT}/mask_classifier.json", "w"), indent=1)
    for nm in sets:
        print(nm, list(zip(res["classifier"][nm]["top_feat"], res["classifier"][nm]["top_gain_share"])))
    print("elapsed", time.time() - t_)
