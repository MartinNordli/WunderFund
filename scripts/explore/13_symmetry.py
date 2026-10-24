"""Invariances: bid/ask mirror (with t0<->t1 swap), i0/i1 roles. Train split only.

 1. Column distribution matching: for each i0/i1 bid column j and ask column l, distance between value
    quantiles of bid_j and +ask_l / -ask_l (and trade dp/dv columns among themselves). Best one-to-one
    matching (Hungarian) and its distance, vs. the typical distance between unrelated columns.
 2. Within-sequence correlation of every feature (level and 10-step diff) with c=(t0+t1)/2 and d=(t0-t1)/2.
    Under a mirror M: corr(f, c) = corr(Mf, c) and corr(f, d) = -corr(Mf, d).
 3. Functional test: ridge on [x, x-x[-10], x-x[-99]] fit for t0 and t1 on 250 seqs (folds 2-4);
    on 120 fold-0 seqs, WP of t0-model(Mx) as a prediction of t1 vs the t1-model(x), for candidate mirrors M.
 4. i0/i1 lead-lag: lift of P(i0 price change at s+lag | i1 price change at s), lag -50..50.
Outputs $WF_RUN_DIR/symmetry.json.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np
from scipy.optimize import linear_sum_assignment

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
t_ = time.time()
names = json.load(open(f"{D}/meta.json"))["features"]
folds = np.load(f"{D}/train_folds.npy")
rng = np.random.default_rng(13)
fit_idx = np.sort(rng.choice(np.where(folds >= 2)[0], 250, replace=False))
ev_idx = np.sort(rng.choice(np.where(folds == 0)[0], 120, replace=False))
QS = np.linspace(0.01, 0.99, 99)
LL = np.arange(-50, 51)


def feats(x):
    l10 = np.vstack([np.repeat(x[:1], 10, 0), x[:-10]])
    l99 = np.vstack([np.repeat(x[:1], 99, 0), x[:-99]])
    return np.hstack([x, x - l10, x - l99])


def load(i):
    X = np.load(f"{D}/train_X.npy", mmap_mode="r"); Yy = np.load(f"{D}/train_y.npy", mmap_mode="r")
    x = np.asarray(X[i], dtype=np.float32); y = np.asarray(Yy[i], dtype=np.float32)
    F = feats(x)[99::5]; yy = y[99::5]
    # within-seq demeaned correlations (level and diff10)
    c, d = (yy[:, 0] + yy[:, 1]) / 2, (yy[:, 0] - yy[:, 1]) / 2
    Fc = F[:, :224] - F[:, :224].mean(0)
    cc, dd = c - c.mean(), d - d.mean()
    num_c, num_d = Fc.T @ cc, Fc.T @ dd
    ss = (Fc ** 2).sum(0)
    # lead-lag i0 vs i1 price changes
    p0 = np.r_[False, np.any(x[1:, 0:22] != x[:-1, 0:22], 1)]
    p1 = np.r_[False, np.any(x[1:, 52:74] != x[:-1, 52:74], 1)]
    n = len(p0); lift = []
    for lag in LL:
        a, b = (p1[:n - lag], p0[lag:]) if lag >= 0 else (p1[-lag:], p0[:n + lag])
        lift.append(np.mean(a & b) / max(a.mean() * b.mean(), 1e-12))
    return F, yy, x[::20], (num_c, num_d, ss, (cc ** 2).sum(), (dd ** 2).sum()), np.array(lift)


def wp(y, p):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); w = np.abs(y); W = w.sum()
    my, mp = (w * y).sum() / W, (w * p).sum() / W
    return float((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))


if __name__ == "__main__":
    with Pool(4) as p:
        fit = p.map(load, fit_idx, chunksize=4)
        ev = p.map(load, ev_idx, chunksize=4)
    print("loaded", time.time() - t_, flush=True)
    res = {}
    xs = np.vstack([o[2] for o in fit])
    Q = np.quantile(xs, QS, axis=0)  # (99, 112)

    def match(A, B, allow_neg=True):
        Dp = np.abs(Q[:, A][:, :, None] - Q[:, B][:, None, :]).mean(0)
        Dm = np.abs(Q[:, A][:, :, None] + Q[::-1, B][:, None, :]).mean(0)  # quantiles of -B are -Q reversed
        Dbest = np.minimum(Dp, Dm) if allow_neg else Dp
        r, c = linear_sum_assignment(Dbest)
        return {names[A[i]]: (names[B[j]], "neg" if (allow_neg and Dm[i, j] < Dp[i, j]) else "pos", round(float(Dbest[i, j]), 4))
                for i, j in zip(r, c)}, float(Dbest[r, c].mean()), float(np.median(Dbest))
    for nm, A, B in [("i0_pbid_vs_pask", range(0, 11), range(11, 22)), ("i0_vbid_vs_vask", range(22, 33), range(33, 44)),
                     ("i0_dp_vs_dp", range(44, 48), range(44, 48)), ("i0_dv_vs_dv", range(48, 52), range(48, 52)),
                     ("i1_pbid_vs_pask", range(52, 63), range(63, 74)), ("i0_pbid_vs_pbid", range(0, 11), range(0, 11))]:
        m, md, med = match(list(A), list(B))
        res[f"match_{nm}"] = {"pairs": m, "mean_matched_dist": md, "median_all_pairs_dist": med}
    # value-level symmetry of each p column: distance between q(x) and q(-x)
    res["self_sign_symmetry_dist"] = {names[j]: round(float(np.abs(Q[:, j] + Q[::-1, j]).mean()), 4) for j in list(range(0, 22)) + list(range(44, 52))}
    print("match", time.time() - t_, flush=True)
    # correlations
    nc = sum(o[3][0] for o in fit); nd = sum(o[3][1] for o in fit); ss = sum(o[3][2] for o in fit)
    vc = sum(o[3][3] for o in fit); vd = sum(o[3][4] for o in fit)
    rc, rd = nc / np.sqrt(ss * vc), nd / np.sqrt(ss * vd)
    fn = names + [n + "_d10" for n in names]
    res["corr_c"] = {fn[j]: round(float(rc[j]), 3) for j in range(224)}
    res["corr_d"] = {fn[j]: round(float(rd[j]), 3) for j in range(224)}
    pairs = {}
    for off, (A, B) in {"lvl": (0, 0), "d10": (112, 112)}.items():
        for g, (a0, b0) in {"i0_p": (0, 11), "i0_v": (22, 33), "i1_p": (52, 63), "i1_v": (74, 85)}.items():
            a = np.arange(a0, a0 + 11) + A; b = np.arange(b0, b0 + 11) + B
            pairs[f"{g}_{off}"] = {"corr_over_j(corr_c_bid,corr_c_ask)": round(float(np.corrcoef(rc[a], rc[b])[0, 1]), 3),
                                   "corr_over_j(corr_d_bid,corr_d_ask)": round(float(np.corrcoef(rd[a], rd[b])[0, 1]), 3),
                                   "mean_corr_d_bid": round(float(rd[a].mean()), 3), "mean_corr_d_ask": round(float(rd[b].mean()), 3),
                                   "mean_corr_c_bid": round(float(rc[a].mean()), 3), "mean_corr_c_ask": round(float(rc[b].mean()), 3)}
    res["bid_ask_pattern"] = pairs
    # functional mirror test
    F = np.vstack([o[0] for o in fit]).astype(np.float64); Yf = np.clip(np.vstack([o[1] for o in fit]).astype(np.float64), -2, 2)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    A1 = np.c_[(F - mu) / sd, np.ones(len(F))]
    Wt = np.abs(Yf)
    B = []
    for j in range(2):
        R = 1e-2 * len(A1) * np.eye(A1.shape[1]); R[-1, -1] = 0
        B.append(np.linalg.solve(A1.T @ (A1 * Wt[:, j:j + 1]) + R * Wt[:, j].mean(), A1.T @ (Wt[:, j] * Yf[:, j])))
    Fe = np.vstack([o[0] for o in ev]).astype(np.float64); Ye = np.vstack([o[1] for o in ev]).astype(np.float64)
    pr = lambda Fm, j: np.c_[(Fm - mu) / sd, np.ones(len(Fm))] @ B[j]
    direct = [wp(Ye[:, 0], pr(Fe, 0)), wp(Ye[:, 1], pr(Fe, 1))]
    res["mirror_test_direct_wp"] = direct

    def mirror(Fm, perm_sign):
        G = Fm.copy()
        for blk in range(3):
            for dst, (src, s) in perm_sign.items():
                G[:, blk * 112 + dst] = s * Fm[:, blk * 112 + src]
        return G
    cands = {}
    swap = {}
    for base in (0, 52):
        for j in range(11):
            swap[base + j] = (base + 11 + j, 1); swap[base + 11 + j] = (base + j, 1)
            swap[base + 22 + j] = (base + 33 + j, 1); swap[base + 33 + j] = (base + 22 + j, 1)
    cands["swap_same_index"] = swap
    cands["swap_same_index_neg_prices"] = {k: (v[0], -1 if (k % 52) < 22 or k >= 52 and (k - 52) < 22 else 1) for k, v in swap.items()}
    # matched version from distribution matching (i0 and i1 price/volume groups), both directions
    mm = {}
    for key, A_, B_ in [("i0_pbid_vs_pask", 0, 11), ("i0_vbid_vs_vask", 22, 33), ("i1_pbid_vs_pask", 52, 63)]:
        for a, (b, sg, _) in res[f"match_{key}"]["pairs"].items():
            ia, ib = names.index(a), names.index(b); s = -1 if sg == "neg" else 1
            mm[ia] = (ib, s); mm[ib] = (ia, s)
    for j in range(11):  # i1 volumes: same index
        mm[74 + j] = (85 + j, 1); mm[85 + j] = (74 + j, 1)
    cands["distribution_matched"] = mm
    for nm, ps in cands.items():
        Fm = mirror(Fe, ps)
        cands_res = {"wp_t1_from_t0model(Mx)": wp(Ye[:, 1], pr(Fm, 0)), "wp_t0_from_t1model(Mx)": wp(Ye[:, 0], pr(Fm, 1)),
                     "corr_pred_t0model(Mx)_vs_t1model(x)": float(np.corrcoef(pr(Fm, 0), pr(Fe, 1))[0, 1])}
        res[f"mirror_{nm}"] = cands_res
        print(nm, cands_res, flush=True)
    # i0 <-> i1 swap: does the t0 model applied to i1-as-i0 still correlate with t0?
    sw = {j: (52 + j, 1) for j in range(52)}; sw.update({52 + j: (j, 1) for j in range(52)})
    Fm = mirror(Fe, sw)
    res["i0_i1_swap"] = {"wp_t0_from_t0model(swapped)": wp(Ye[:, 0], pr(Fm, 0)), "direct": direct[0]}
    res["i0_lifts_after_i1_price_change"] = {int(l): round(float(v), 3) for l, v in zip(LL, np.mean([o[4] for o in fit], 0)) if l % 5 == 0 or abs(l) <= 3}
    json.dump(res, open(f"{OUT}/symmetry.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("corr_c", "corr_d")}, indent=1)); print("elapsed", time.time() - t_)
