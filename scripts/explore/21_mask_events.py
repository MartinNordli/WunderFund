"""Relate the official vault is_scored mask to feature events (analysis only, decision D4).

Per vault sequence (all 1873, required rows 99-19999): P(scored | event) for many feature-change events at
lags -3..+3 (positive lag = event in the future, analysis only), scored share by steps since / until the
last / next i0 price change, and per-sequence scored share vs activity and predicted unit group.
Outputs $WF_RUN_DIR/mask_events.json and mask_seq.npy.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
REPO = os.environ.get("WF_REPO", ".")
t_ = time.time()
SENT = -5.1993
GROUPS = {"i0_bid_p": (0, 11), "i0_ask_p": (11, 22), "i0_p": (0, 22), "i0_v": (22, 44), "i0_bid_v": (22, 33),
          "i0_ask_v": (33, 44), "i0_dp": (44, 48), "i0_dv": (48, 52), "i1_p": (52, 74), "i1_v": (74, 96),
          "i1_dp": (96, 100), "i1_dv": (100, 104), "all": (0, 112)}
LAGS = range(-3, 4)
CAP = 300


def since_until(ev):
    n = len(ev)
    idx = np.where(ev)[0]
    pos = np.arange(n)
    j = np.searchsorted(idx, pos, side="right") - 1          # last event <= pos
    since = np.where(j >= 0, pos - idx[np.clip(j, 0, None)], 10**6) if len(idx) else np.full(n, 10**6)
    k = np.searchsorted(idx, pos, side="left")               # next event >= pos
    until = np.where(k < len(idx), idx[np.clip(k, 0, len(idx) - 1)] - pos, 10**6) if len(idx) else np.full(n, 10**6)
    return since, until


def one(i):
    X = np.load(f"{D}/vault_X.npy", mmap_mode="r")
    M = np.load(f"{D}/vault_mask.npy", mmap_mode="r")
    x = np.asarray(X[i]); m = np.asarray(M[i])
    ch = {g: np.r_[False, np.any(x[1:, a:b] != x[:-1, a:b], 1)] for g, (a, b) in GROUPS.items()}
    for j in range(104, 112):
        ch[f"a{j - 104}"] = np.r_[False, x[1:, j] != x[:-1, j]]
    ch["a7_sent"] = np.abs(x[:, 111] - SENT) < 1e-3
    ch["a5_sent"] = np.abs(x[:, 109] - SENT) < 1e-3
    ch["a6_sent"] = np.abs(x[:, 110] - SENT) < 1e-3
    ch["i0_eq_i1"] = np.all(x[:, 0:22] == x[:, 52:74], 1)
    ch["i0_dp_not_p"] = ch["i0_dp"] & ~ch["i0_p"]
    ch["i0_dv_not_p"] = ch["i0_dv"] & ~ch["i0_p"]
    ch["i0_v_not_p"] = ch["i0_v"] & ~ch["i0_p"]
    R = slice(99, 20000)
    mr = m[R]
    res = {"n": int(mr.size), "ns": int(mr.sum()), "ev": {}}
    for k, e in ch.items():
        for L in LAGS:
            # event at s+L
            if L >= 0:
                el = np.r_[e[L:], np.zeros(L, bool)]
            else:
                el = np.r_[np.zeros(-L, bool), e[:L]]
            el = el[R]
            res["ev"][f"{k}@{L}"] = (int(el.sum()), int((el & mr).sum()))
    since, until = since_until(ch["i0_p"])
    s = np.minimum(since[R], CAP); u = np.minimum(until[R], CAP)
    res["since_all"] = np.bincount(s, minlength=CAP + 1); res["since_m"] = np.bincount(s[mr], minlength=CAP + 1)
    res["until_all"] = np.bincount(u, minlength=CAP + 1); res["until_m"] = np.bincount(u[mr], minlength=CAP + 1)
    since1, until1 = since_until(ch["i1_p"])
    s = np.minimum(since1[R], CAP); u = np.minimum(until1[R], CAP)
    res["since1_all"] = np.bincount(s, minlength=CAP + 1); res["since1_m"] = np.bincount(s[mr], minlength=CAP + 1)
    res["until1_all"] = np.bincount(u, minlength=CAP + 1); res["until1_m"] = np.bincount(u[mr], minlength=CAP + 1)
    # epoch-level: is the mask constant within i0 price epochs?
    ep = np.cumsum(ch["i0_p"])[R]
    _, inv = np.unique(ep, return_inverse=True)
    es = np.bincount(inv, weights=mr); en = np.bincount(inv)
    frac = es / en
    res["epoch_frac_hist"] = np.histogram(frac, bins=[0, 1e-9, .2, .4, .6, .8, 1 - 1e-9, 1.0001], weights=en)[0]
    # per-seq summary
    seq = [mr.mean(), ch["i0_p"][R].mean(), ch["i1_p"][R].mean(), ch["i0_dp"][R].mean(), ch["i0_v"][R].mean(),
           ch["a7_sent"][R].mean(), ch["i0_eq_i1"][R].mean(), x[R, 106].mean(), x[R, 107].mean(),
           ch["all"][R].mean()]
    res["seq"] = np.array(seq)
    return res


if __name__ == "__main__":
    with Pool(4) as p:
        outs = p.map(one, range(1873), chunksize=8)
    print("done", time.time() - t_, flush=True)
    N = sum(o["n"] for o in outs); NS = sum(o["ns"] for o in outs)
    base = NS / N
    res = {"base_share": base, "events": {}}
    for k in outs[0]["ev"]:
        a = sum(o["ev"][k][0] for o in outs); b = sum(o["ev"][k][1] for o in outs)
        res["events"][k] = {"p_event": round(a / N, 4), "p_scored_given_event": round(b / max(a, 1), 4),
                            "p_scored_given_not": round((NS - b) / max(N - a, 1), 4),
                            "recall": round(b / NS, 4)}
    for nm in ("since", "until", "since1", "until1"):
        A = sum(o[f"{nm}_all"] for o in outs); B = sum(o[f"{nm}_m"] for o in outs)
        res[f"p_scored_by_{nm}"] = {int(j): [round(float(B[j] / max(A[j], 1)), 4), round(float(A[j] / N), 4)] for j in list(range(0, 21)) + [30, 50, 100, 200, 300]}
    eh = sum(o["epoch_frac_hist"] for o in outs)
    res["row_share_by_epoch_scored_frac"] = dict(zip(["0", "0-.2", ".2-.4", ".4-.6", ".6-.8", ".8-1", "1"], (eh / eh.sum()).round(4).tolist()))
    S = np.stack([o["seq"] for o in outs])
    np.save(f"{OUT}/mask_seq.npy", S)
    names = ["share", "i0_p_rate", "i1_p_rate", "i0_dp_rate", "i0_v_rate", "a7_sent", "i0_eq_i1", "a2_mean", "a3_mean", "any_change_rate"]
    res["seq_corr_with_share"] = {n: round(float(np.corrcoef(S[:, 0], S[:, j])[0, 1]), 3) for j, n in enumerate(names) if j}
    res["seq_spearman_with_share"] = {n: round(float(np.corrcoef(np.argsort(np.argsort(S[:, 0])), np.argsort(np.argsort(S[:, j])))[0, 1]), 3) for j, n in enumerate(names) if j}
    # predicted unit group of vault seqs (classifier as in 16_vault_shift.py)
    import lightgbm as lgb
    units = np.load(f"{REPO}/runs/explore/train_units.npy")
    UL = np.array([0.12543, 0.24133, 0.46854, 0.65687])
    g_tr = np.abs(np.round(units, 5)[:, None] - UL[None]).argmin(1)
    Str = np.load(f"{REPO}/runs/explore/seqsum_train.npy"); tri = np.load(f"{REPO}/runs/explore/seqsum_train_idx.npy")
    Sva = np.load(f"{REPO}/runs/explore/seqsum_vault.npy")
    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, colsample_bytree=0.5, n_jobs=4, verbose=-1)
    clf.fit(Str, g_tr[tri])
    gv = clf.predict(Sva)
    np.save(f"{OUT}/vault_pred_group.npy", gv)
    res["by_pred_unit"] = {str(UL[g]): {"n_seq": int((gv == g).sum()), "mean_share": round(float(S[gv == g, 0].mean()), 4),
                                        "median_share": round(float(np.median(S[gv == g, 0])), 4),
                                        "row_share_of_scored": round(float(S[gv == g, 0].sum() / S[:, 0].sum()), 4),
                                        "mean_i0_p_rate": round(float(S[gv == g, 1].mean()), 4)} for g in range(4)}
    q = np.quantile(S[:, 1], np.linspace(0, 1, 6))
    b = np.clip(np.searchsorted(q, S[:, 1], side="right") - 1, 0, 4)
    res["share_by_i0_rate_quintile"] = [round(float(S[b == j, 0].mean()), 4) for j in range(5)]
    json.dump(res, open(f"{OUT}/mask_events.json", "w"), indent=1)
    ev = sorted(res["events"].items(), key=lambda kv: -kv[1]["p_scored_given_event"])
    for k, v in ev[:40]:
        print(k, v)
    for k in ("p_scored_by_since", "p_scored_by_until", "p_scored_by_since1", "p_scored_by_until1", "row_share_by_epoch_scored_frac",
              "seq_corr_with_share", "seq_spearman_with_share", "by_pred_unit", "share_by_i0_rate_quintile"):
        print(k, res[k])
    print("elapsed", time.time() - t_)
