"""Emulate the official is_scored mask from features and measure its score effect on train labels.

Analysis instrument (decision D4: the vault mask is used only to characterise it and to define a search mask;
nothing here is a model input). g = LightGBM P(is_scored | row features), fit on 600 vault sequences (row
stride 5), evaluated on 300 other vault sequences. Two feature sets:
  A: raw-feature only (x, dx, x-x[-10], change flags (now, lag 1), steps since last change, change counts
     over 100/1000 steps, sequence-so-far and whole-sequence change rates). Whole-sequence rates are fine for
     an evaluation mask (never a model input).
  B: A + baseline-GRU (runs/baseline-gru-v2-s0) prediction features (|p0-p1|/2, (p0+p1)/2, p0, p1, causal
     EMA-100 of |dir|, sequence mean of |dir|).
Score effect: the GRU's 256 held-out train sequences (its internal validation set; out-of-sample preds from
24_mask_fingerprint.py) with TRAIN labels. WP on all required rows vs on emulated masks:
  soft (metric weight x g), Bernoulli(g) samples (5 seeds), deterministic top rows (vault-calibrated threshold).
Also with train rows reweighted to the vault's predicted unit-group mix of SCORED rows.
Saves boosters to $WF_RUN_DIR/mask_g.pkl and results to $WF_RUN_DIR/mask_emulate.json.
"""
import json, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np

REPO = os.environ.get("WF_REPO", ".")
D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
GRU = f"{REPO}/runs/baseline-gru-v2-s0"
t_ = time.time()
SHARE = 3528273 / 37274573
UL = np.array([0.12543, 0.24133, 0.46854, 0.65687])
GR = [(0, 22), (22, 44), (44, 48), (48, 52), (52, 74), (74, 96), (96, 100), (100, 104)]
rng = np.random.default_rng(26)
perm = rng.permutation(1873)
FIT, EVA = np.sort(perm[:600]), np.sort(perm[600:900])
STRIDE = 5


def lag(a, k):
    return np.vstack([np.repeat(a[:1], k, 0), a[:-k]])


def since(ev):
    idx = np.where(ev)[0]; pos = np.arange(len(ev))
    if not len(idx):
        return np.full(len(ev), 5000, np.float32)
    j = np.searchsorted(idx, pos, side="right") - 1
    return np.where(j >= 0, pos - idx[np.clip(j, 0, None)], 5000).astype(np.float32)


def feats(x, p):
    """x [20000,112] float32, p [20000,2] GRU preds -> (A [20000,nA], B extra [20000,6])."""
    x = x.astype(np.float32)
    dx = x - lag(x, 1)
    ch = np.stack([np.any(dx[:, a:b] != 0, 1) for a, b in GR] + [dx[:, j] != 0 for j in range(104, 112)], 1).astype(np.float32)
    sn = np.stack([since(ch[:, j] > 0) for j in range(ch.shape[1])], 1)
    cs = np.cumsum(ch, 0)
    so_far = cs / np.arange(1, 20001, dtype=np.float32)[:, None]
    seqrate = ch[99:].mean(0)[None].repeat(20000, 0)
    A = np.hstack([x, dx, x - lag(x, 10), ch, lag(ch, 1), sn, cs - lag(cs, 100), cs - lag(cs, 1000), so_far, seqrate])
    ad = np.abs(p[:, 0] - p[:, 1]) / 2
    ema = np.zeros_like(ad); a = 0.0; al = 1 / 100
    for i in range(len(ad)):
        a += al * (ad[i] - a); ema[i] = a
    Bx = np.stack([ad, (p[:, 0] + p[:, 1]) / 2, p[:, 0], p[:, 1], ema, np.full_like(ad, ad[99:].mean())], 1).astype(np.float32)
    return A, Bx


def vault_rows(i):
    X = np.load(f"{D}/vault_X.npy", mmap_mode="r"); M = np.load(f"{D}/vault_mask.npy", mmap_mode="r")
    P = np.load(f"{GRU}/preds/vault.npy", mmap_mode="r")
    A, Bx = feats(np.asarray(X[i]), np.asarray(P[i]).astype(np.float32))
    r = slice(99, 20000, STRIDE)
    return A[r], Bx[r], np.asarray(M[i])[r], np.full(len(A[r]), i)


def train_rows(i):
    X = np.load(f"{D}/train_X.npy", mmap_mode="r")
    P = np.load(f"{OUT}/gru_val_preds.npy", mmap_mode="r")
    j = int(np.searchsorted(VAL, i))
    A, Bx = feats(np.asarray(X[i]), np.asarray(P[j]).astype(np.float32))
    return A[99:], Bx[99:]


VAL = np.load(f"{OUT}/gru_val_idx.npy")


def wp_w(y, p, extra=None):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); w = np.abs(y) * (1.0 if extra is None else extra)
    my = np.sum(w * y) / w.sum(); mp = np.sum(w * p) / w.sum()
    return float(np.sum(w * (y - my) * (p - mp)) / np.sqrt(np.sum(w * (y - my) ** 2) * np.sum(w * (p - mp) ** 2)))


def S(Y, P, extra=None):
    return round(float(np.mean([wp_w(Y[:, j], P[:, j], extra) for j in range(2)])), 4)


if __name__ == "__main__":
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, average_precision_score
    with Pool(4) as pool:
        parts = pool.map(vault_rows, np.r_[FIT, EVA], chunksize=4)
    A = np.vstack([q[0] for q in parts]); Bx = np.vstack([q[1] for q in parts])
    m = np.concatenate([q[2] for q in parts]); sid = np.concatenate([q[3] for q in parts]); del parts
    isf = np.isin(sid, FIT)
    print("vault rows", A.shape, time.time() - t_, flush=True)
    res = {"fit_seqs": len(FIT), "eval_seqs": len(EVA)}
    models = {}
    for nm in ("A", "B"):
        Z = A if nm == "A" else np.hstack([A, Bx])
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=200, colsample_bytree=0.5,
                                 subsample=0.7, subsample_freq=1, n_jobs=4, verbose=-1)
        clf.fit(Z[isf], m[isf])
        pr = clf.predict_proba(Z[~isf])[:, 1]
        thr = float(np.quantile(clf.predict_proba(Z[isf])[:, 1], 1 - SHARE))
        sel = pr >= thr
        es = sid[~isf]; _, inv = np.unique(es, return_inverse=True)
        seq_true = np.bincount(inv, weights=m[~isf]) / np.bincount(inv); seq_pred = np.bincount(inv, weights=pr) / np.bincount(inv)
        mm = m[~isf]
        res[nm] = {"auc": round(float(roc_auc_score(mm, pr)), 4), "ap": round(float(average_precision_score(mm, pr)), 4),
                   "sum_p_over_sum_m": round(float(pr.sum() / mm.sum()), 4), "thr_fit_share": thr,
                   "det_precision": round(float(mm[sel].mean()), 4), "det_recall": round(float(mm[sel].sum() / mm.sum()), 4),
                   "det_share": round(float(sel.mean()), 4),
                   "bernoulli_expected_precision": round(float((pr * mm).sum() / pr.sum()), 4),
                   "bernoulli_expected_recall": round(float((pr * mm).sum() / mm.sum()), 4),
                   "seq_share_corr": round(float(np.corrcoef(seq_true, seq_pred)[0, 1]), 4)}
        models[nm] = clf.booster_.model_to_string()
        print(nm, res[nm], time.time() - t_, flush=True)
    del A, Bx, Z
    pickle.dump({"models": models, "thr": {k: res[k]["thr_fit_share"] for k in ("A", "B")}}, open(f"{OUT}/mask_g.pkl", "wb"))

    # score effect on the GRU's held-out train sequences
    Ytr = np.load(f"{D}/train_y.npy", mmap_mode="r")
    Pv = np.load(f"{OUT}/gru_val_preds.npy", mmap_mode="r")
    bst = {k: lgb.Booster(model_str=s) for k, s in models.items()}
    G = {"A": [], "B": []}; Y = []; P = []; grp = []
    for c0 in range(0, len(VAL), 32):
        chunk = VAL[c0:c0 + 32]
        with Pool(4) as pool:
            parts = pool.map(train_rows, chunk)
        for i, (a, bx) in zip(chunk, parts):
            G["A"].append(bst["A"].predict(a, num_threads=4).astype(np.float32))
            G["B"].append(bst["B"].predict(np.hstack([a, bx]), num_threads=4).astype(np.float32))
            y = np.asarray(Ytr[i, 99:]).astype(np.float64); Y.append(y)
            P.append(np.asarray(Pv[int(np.searchsorted(VAL, i)), 99:]).astype(np.float64))
            nz = np.abs(y[:, 0][y[:, 0] != 0]); grp.append(int(np.abs(nz.min() - UL).argmin()))
        print("train chunk", c0, time.time() - t_, flush=True)
    L = len(Y[0]); grp = np.array(grp); grow = np.repeat(grp, L)
    Y = np.vstack(Y); P = np.vstack(P); G = {k: np.concatenate(v) for k, v in G.items()}
    np.save(f"{OUT}/mask_g_trainval.npy", np.stack([G["A"], G["B"]], 1))
    # unit-mix reweighting: train-val groups -> vault scored-row group mix (from 21_mask_events.py)
    ev = json.load(open(f"{OUT}/mask_events.json"))
    vs = np.array([ev["by_pred_unit"][str(u)]["row_share_of_scored"] for u in UL])
    va = np.array([ev["by_pred_unit"][str(u)]["n_seq"] for u in UL], float); va /= va.sum()
    tr_mix = np.bincount(grp, minlength=4) / len(grp)
    w_all = (va / tr_mix)[grow]     # all vault rows mix (vault seqs all have 19901 required rows)
    w_sc = (vs / tr_mix)[grow]      # vault scored-row mix
    r = {"n_seq": int(len(grp)), "group_counts": np.bincount(grp, minlength=4).tolist(),
         "all_rows": S(Y, P), "all_rows_vault_unit_mix": S(Y, P, w_all)}
    rr = rng.random(len(Y)) < SHARE
    r["random_9.47%"] = S(Y[rr], P[rr])
    for k in ("A", "B"):
        g = G[k].astype(np.float64)
        r[f"{k}_mean_g"] = round(float(g.mean()), 4)
        r[f"{k}_soft"] = S(Y, P, g)
        r[f"{k}_soft_scored_unit_mix"] = S(Y, P, g * w_sc)
        bs = []
        for s in range(5):
            b = np.random.default_rng(100 + s).random(len(g)) < g
            bs.append(S(Y[b], P[b]))
        r[f"{k}_bernoulli_mean5"] = round(float(np.mean(bs)), 4); r[f"{k}_bernoulli_sd5"] = round(float(np.std(bs)), 4)
        det = g >= res[k]["thr_fit_share"]
        r[f"{k}_det_vault_thr_share"] = round(float(det.mean()), 4); r[f"{k}_det_vault_thr"] = S(Y[det], P[det])
        q = g >= np.quantile(g, 1 - SHARE)
        r[f"{k}_det_top9.47%"] = S(Y[q], P[q])
        r[f"{k}_soft_by_group"] = {str(UL[j]): S(Y[grow == j], P[grow == j], g[grow == j]) for j in range(4)}
        r[f"{k}_all_by_group"] = {str(UL[j]): S(Y[grow == j], P[grow == j]) for j in range(4)}
        # sequence bootstrap SE of the soft-mask gain
        gains = []
        for s in range(100):
            pick = np.random.default_rng(1000 + s).integers(0, len(grp), len(grp))
            rows = (pick[:, None] * L + np.arange(L)[None]).ravel()
            gains.append(S(Y[rows], P[rows], g[rows]) - S(Y[rows], P[rows]))
        r[f"{k}_soft_gain_seq_bootstrap"] = [round(float(np.mean(gains)), 4), round(float(np.std(gains)), 4)]
        print(k, {kk: v for kk, v in r.items() if kk.startswith(k)}, time.time() - t_, flush=True)
    res["gru_val_score"] = r
    json.dump(res, open(f"{OUT}/mask_emulate.json", "w"), indent=1)
    print(json.dumps(res, indent=1)); print("elapsed", time.time() - t_)
