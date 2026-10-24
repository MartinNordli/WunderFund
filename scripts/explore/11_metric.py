"""Metric response, is_scored hypotheses and error concentration, on train-split reference predictions.

Input: $WF_RUN_DIR/ref/ from 10_refpreds.py (set A = 600 fold-0 seqs for evaluation, set B = 300 fold-1
seqs to fit post-hoc calibrations). All numbers are global WP (eval/metric.py conventions) on set A
unless stated. Sequence-bootstrap SEs (paired where a difference is reported).
Outputs $WF_RUN_DIR/metric_response.json.
"""
import json, os, sys, time
import numpy as np

REPO = os.environ.get("WF_REPO", ".")
sys.path.insert(0, REPO)
from eval.metric import seq_stats, score_from_stats, bootstrap_counts  # noqa: E402

OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
R = f"{OUT}/ref"
t_ = time.time()
meta = json.load(open(f"{R}/meta.json"))
L = meta["L"]
SM = np.load(f"{R}/seqmeta.npy")
nS = len(SM)
Y = np.load(f"{R}/y.npy").astype(np.float64)
P = {k: np.load(f"{R}/{k}.npy").astype(np.float64) for k in meta["pred_keys"]}
AT = np.load(f"{R}/attr.npy")
si = np.repeat(np.arange(nS), L)
step = np.tile(np.arange(99, 99 + L), nS)
g_row = np.repeat(SM[:, 2].astype(int), L)
isA = np.repeat(SM[:, 3] == 0, L)
isB = ~isA
Yc = np.clip(Y, -2, 2)
Wt = np.abs(Yc)
UL = [0.12543, 0.24133, 0.46854, 0.65687]
VAULT_MIX = np.array([0.212, 0.185, 0.230, 0.372])
res = {"n_seq_A": int((SM[:, 3] == 0).sum()), "n_seq_B": int((SM[:, 3] == 1).sum())}
CNT = bootstrap_counts(int(nS), 300, 11)
CNT[:, SM[:, 3] == 1] = 0  # bootstrap only A sequences
CNT = CNT * nS / max(1, (SM[:, 3] == 0).sum())


def wp1(y, p, w=None):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2)
    w = np.abs(y) if w is None else w * np.abs(y)
    W = w.sum(); my = (w * y).sum() / W; mp = (w * p).sum() / W
    return float((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))


def S(p, m=None, roww=None):
    m = isA if m is None else (m & isA)
    r = [wp1(Y[m, k], p[m, k], None if roww is None else roww[m]) for k in range(2)]
    return round(float(np.mean(r)), 4)


def stats(p, m=None):
    m = isA if m is None else (m & isA)
    return seq_stats(Y.astype(np.float32), p.astype(np.float32), m, si, nS)[0]


def se(p, m=None):
    _, b = score_from_stats(stats(p, m), CNT)
    return round(float(np.std(b)), 4)


def paired(pa, pb, m=None):
    _, a = score_from_stats(stats(pa, m), CNT); _, b = score_from_stats(stats(pb, m), CNT)
    return {"diff": round(float(np.mean(a - b)), 4), "se": round(float(np.std(a - b)), 4)}


def wmean_by(v, key, w, n):
    return np.bincount(key, weights=w * v, minlength=n) / np.maximum(np.bincount(key, weights=w, minlength=n), 1e-12)


# vault-mix row weights (reweight A sequences so the unit-group mix matches the predicted vault mix)
mixA = np.array([np.mean(SM[SM[:, 3] == 0, 2] == g) for g in range(4)])
vw_row = (VAULT_MIX / mixA)[g_row]
res["unit_mix_A"] = mixA.round(3).tolist()

# ---------------- 1a. base scores
base = {}
for k, p in P.items():
    base[k] = {"S": S(p), "se": se(p), "S_vault_mix": S(p, roww=vw_row),
               "frac_abs_pred_gt2": float(np.mean(np.abs(p[isA]) > 2))}
res["base"] = base
res["paired_weighted_minus_unweighted"] = {"ridge": paired(P["ridge_w"], P["ridge_clip"]), "lgb": paired(P["lgb_w"], P["lgb_mse"])}
res["paired_clip_minus_raw_ridge"] = paired(P["ridge_clip"], P["ridge_raw"])
print("base", json.dumps(base), time.time() - t_, flush=True)
REF = "lgb_w"
p0 = P[REF]

# ---------------- 1b. clipping response: global scale factor (only matters through clipping)
res["global_scale_response_lgb_w"] = {str(m): S(p0 * m) for m in (0.5, 1, 1.5, 2, 3, 5)}
# target clipping: how much of y weight is clipped, and WP of the oracle y itself vs clip
res["clip_facts"] = {"frac_rows_abs_y_gt2": float(np.mean(np.abs(Y[isA]) > 2)),
                     "weight_share_clipped_rows": float(Wt[isA][np.abs(Y[isA]) >= 2].sum() / Wt[isA].sum())}

# ---------------- 1c. zero rows: predictions on y==0 rows are irrelevant (w=0) -- check numerically
z = (Y == 0)
pz = p0.copy(); pz[z] = np.random.default_rng(0).normal(0, 5, z.sum())
res["zero_rows"] = {"frac_zero_t0": float(z[isA, 0].mean()), "S_with_noise_on_zero_rows": S(pz), "S_ref": S(p0)}
# MSE fit estimates E[y|x] = (1-pi0) * E[y|x, y!=0]; the metric optimum is E[|y|y|x]/E[|y||x]. Show the
# relation between the two predictors' ratio and the zero share per sequence
pzs = np.bincount(si, weights=(Y[:, 0] == 0).astype(float), minlength=nS) / L
sd_mse = np.array([P["lgb_mse"][si == s, 0].std() for s in range(nS)])
sd_w = np.array([P["lgb_w"][si == s, 0].std() for s in range(nS)])
res["zero_rows"]["corr_seq_zero_share_vs_std_ratio_mse_over_w"] = float(np.corrcoef(pzs, sd_mse / sd_w)[0, 1])

# ---------------- 1d. per-sequence level / scale (oracle bounds) and per-group calibration (legal: fit on B)
def per_seq_affine(p, which):
    out = p.copy()
    for k in range(2):
        w = Wt[:, k]; y = Yc[:, k]; x = np.clip(p[:, k], -2, 2)
        W = np.bincount(si, weights=w, minlength=nS) + 1e-12
        mx = np.bincount(si, weights=w * x, minlength=nS) / W; my = np.bincount(si, weights=w * y, minlength=nS) / W
        if which == "offset":
            out[:, k] = x + (my - mx)[si]
        else:
            cxy = np.bincount(si, weights=w * (x - mx[si]) * (y - my[si]), minlength=nS) / W
            vx = np.bincount(si, weights=w * (x - mx[si]) ** 2, minlength=nS) / W + 1e-12
            b = cxy / vx
            out[:, k] = my[si] + b[si] * (x - mx[si]) if which == "affine" else mx[si] + b[si] * (x - mx[si]) + 0 * my[si]
    return out


def group_affine(p, fitmask):
    out = p.copy(); coef = {}
    for k in range(2):
        for g in range(4):
            m = fitmask & (g_row == g)
            w = Wt[m, k]; x = np.clip(p[m, k], -2, 2); y = Yc[m, k]
            A = np.c_[np.ones(len(x)), x]
            b = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * y))
            mm = g_row == g
            out[mm, k] = b[0] + b[1] * np.clip(p[mm, k], -2, 2)
            coef[f"t{k}_g{g}"] = [round(float(b[0]), 3), round(float(b[1]), 3)]
    return out, coef


lev = {}
lev["ref"] = S(p0)
lev["oracle_per_seq_offset"] = S(per_seq_affine(p0, "offset"))
lev["oracle_per_seq_scale_only"] = S(per_seq_affine(p0, "scale"))
lev["oracle_per_seq_affine"] = S(per_seq_affine(p0, "affine"))
ga, coefB = group_affine(p0, isB)
lev["group_affine_fit_on_B"] = S(ga); lev["group_affine_fit_on_B_vault_mix"] = S(ga, roww=vw_row)
lev["ref_vault_mix"] = S(p0, roww=vw_row)
lev["paired_group_affine_minus_ref"] = paired(ga, p0)
lev["group_affine_coefs_B"] = coefB
gr, coefR = group_affine(P["ridge_w"], isB)
lev["ridge_w"] = S(P["ridge_w"]); lev["ridge_w_group_affine_B"] = S(gr)
lev["paired_ridge_group_affine_minus_ref"] = paired(gr, P["ridge_w"])
# level-only predictors
gm = np.stack([wmean_by(Yc[:, k], g_row * 0 + g_row, Wt[:, k] * isB, 4)[g_row] for k in range(2)], 1)
lev["predict_group_wmean_only(B)"] = S(gm)
sm = np.stack([wmean_by(Yc[:, k], si, Wt[:, k], nS)[si] for k in range(2)], 1)
lev["oracle_predict_seq_wmean_only"] = S(sm)
# within-sequence part only: demeaned prediction (per-seq weighted mean removed, then add the group mean)
pd_ = per_seq_affine(p0, "offset") - sm  # = p - mean_s(p)
lev["ref_seq_demeaned"] = S(pd_)
lev["ref_seq_demeaned_plus_group_mean"] = S(pd_ + gm)
res["level_scale"] = lev
print("level", json.dumps(lev), time.time() - t_, flush=True)

# exact covariance decomposition: between-group, between-seq-within-group, within-seq (weighted, t0)
def covdec(p, k=0):
    m = isA; w = Wt[m, k]; y = Yc[m, k]; x = np.clip(p[m, k], -2, 2); s = si[m]; g = g_row[m]
    W = w.sum()
    my, mx = (w * y).sum() / W, (w * x).sum() / W
    tot = (w * (y - my) * (x - mx)).sum() / W
    ys, xs = wmean_by(y, s, w, nS)[s], wmean_by(x, s, w, nS)[s]
    yg, xg = wmean_by(y, g, w, 4)[g], wmean_by(x, g, w, 4)[g]
    return {"between_group": float((w * (yg - my) * (xg - mx)).sum() / W / tot),
            "between_seq_within_group": float((w * (ys - yg) * (xs - xg)).sum() / W / tot),
            "within_seq": float((w * (y - ys) * (x - xs)).sum() / W / tot)}


res["cov_decomposition_t0"] = {"lgb_w": covdec(p0), "oracle_y": covdec(Y)}
print("covdec", res["cov_decomposition_t0"], time.time() - t_, flush=True)

# ---------------- 2. c/d mix: is 1:1 optimal?
ch, dh = (p0[:, 0] + p0[:, 1]) / 2, (p0[:, 0] - p0[:, 1]) / 2
mix = {}
for k, sg in ((0, 1), (1, -1)):
    m = isB; w = Wt[m, k]
    A = np.c_[np.ones(m.sum()), ch[m], sg * dh[m]]
    b = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * Yc[m, k]))
    mix[f"t{k}_coef_c_d"] = [round(float(b[1]), 3), round(float(b[2]), 3)]
pm = np.stack([ch * mix["t0_coef_c_d"][0] + dh * mix["t0_coef_c_d"][1], ch * mix["t1_coef_c_d"][0] - dh * mix["t1_coef_c_d"][1]], 1)
mix["S_refit_mix"] = S(pm); mix["S_ref"] = S(p0); mix["paired_refit_minus_ref"] = paired(pm, p0)
mix["S_c_hat_only"] = S(np.stack([ch, ch], 1)); mix["S_d_hat_only"] = S(np.stack([dh, -dh], 1))
mix["pearson_c_hat_c"] = float(np.corrcoef(ch[isA], (Y[isA, 0] + Y[isA, 1]) / 2)[0, 1])
mix["pearson_d_hat_d"] = float(np.corrcoef(dh[isA], (Y[isA, 0] - Y[isA, 1]) / 2)[0, 1])
res["c_d_mix"] = mix
print("mix", mix, time.time() - t_, flush=True)

# ---------------- 4. is_scored hypotheses: WP on subsets of rows (the mask is per row, shared by t0/t1)
k0 = np.round(Y[:, 0] / np.array(UL)[g_row]); k1 = np.round(Y[:, 1] / np.array(UL)[g_row])
prevY = np.r_[np.nan, Y[:-1, 0]]; prevY[step == 99] = np.nan
nextY = np.r_[Y[1:, 0], np.nan]; nextY[step == 99 + L - 1] = np.nan
r = np.random.default_rng(3).random(len(Y))
amax = np.maximum(np.abs(Y[:, 0]), np.abs(Y[:, 1]))
subsets = {
    "all": np.ones(len(Y), bool),
    "random_9.5pct": r < 0.095,
    "k0!=0_and_k1!=0": (k0 != 0) & (k1 != 0),
    "max|t|>=1": amax >= 1, "max|t|>=1.5": amax >= 1.5, "max|t|>=2": amax >= 2,
    "max|t|<1": amax < 1,
    "k0+k1==-1": (k0 + k1) == -1, "k0+k1==-2": (k0 + k1) == -2, "k0+k1>=0": (k0 + k1) >= 0,
    "t0_changed_vs_prev_step": (Y[:, 0] != prevY) & ~np.isnan(prevY),
    "t0_changes_next_step": (Y[:, 0] != nextY) & ~np.isnan(nextY),
    "t0_or_t1_changed_vs_prev": ((Y[:, 0] != prevY) | (Y[:, 1] != np.r_[np.nan, Y[:-1, 1]])) & ~np.isnan(prevY),
    "i0_price_and_trade_changed": (AT[:, 0] == 1) & (AT[:, 2] == 1),
    "i0_trade_changed_price_unchanged": (AT[:, 0] == 0) & (AT[:, 2] == 1),
    "i0_price_changed": AT[:, 0] == 1, "i0_price_unchanged": AT[:, 0] == 0,
    "i1_price_changed": AT[:, 1] == 1,
    "i0_trade_changed": AT[:, 2] == 1, "i0_no_trade_change": AT[:, 2] == 0,
    "i0_eq_i1_prices": AT[:, 3] == 1, "i0_ne_i1_prices": AT[:, 3] == 0,
    "a7_sentinel": AT[:, 4] == 1, "a7_not_sentinel": AT[:, 4] == 0,
    "a5_sentinel": AT[:, 5] == 1,
    "activity100_top10pct": AT[:, 6] >= np.quantile(AT[isA, 6], 0.9),
    "activity100_zero": AT[:, 6] == 0,
    "activity1000_top20pct": AT[:, 7] >= np.quantile(AT[isA, 7], 0.8),
    "activity1000_bottom20pct": AT[:, 7] <= np.quantile(AT[isA, 7], 0.2),
    "step<1000": step < 1000, "step>=10000": step >= 10000, "step>=18000": step >= 18000,
    "step%10==0": step % 10 == 0,
    "|pred_t0|_top10pct": np.abs(p0[:, 0] - np.median(p0[isA, 0])) >= np.quantile(np.abs(p0[isA, 0] - np.median(p0[isA, 0])), 0.9),
}
for g in range(4):
    subsets[f"unit_{UL[g]}"] = g_row == g
# price change in last 10 steps
cs = np.cumsum(AT[:, 0].astype(np.int64))
recent = cs - np.r_[np.zeros(10, np.int64), cs[:-10]]
subsets["i0_price_changed_in_last10"] = recent > 0
sub = {}
for nm, m in subsets.items():
    sub[nm] = {"row_share": round(float(m[isA].mean()), 4), "S_lgb_w": S(p0, m), "S_ridge_w": S(P["ridge_w"], m),
               "weight_share": round(float(Wt[isA & m].sum() / Wt[isA].sum()), 4)}
res["subsets"] = sub
for nm in ("max|t|>=1", "k0!=0_and_k1!=0", "i0_price_changed", "t0_changes_next_step", "unit_0.12543", "unit_0.65687"):
    res["subsets"][nm]["se_lgb_w"] = se(p0, subsets[nm])
print("subsets", time.time() - t_, flush=True)
for nm, v in sub.items():
    print(f"  {nm:32s} {v}")

# ---------------- 6. error concentration: residual after the globally optimal affine map (fit on A), t0 and t1
conc = {}
for k in range(2):
    m = isA; w = Wt[m, k]; x = np.clip(p0[m, k], -2, 2); y = Yc[m, k]
    A = np.c_[np.ones(len(x)), x]
    b = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * y))
    e2 = w * (y - A @ b) ** 2
    my = (w * y).sum() / w.sum(); v2 = w * (y - my) ** 2
    bins = {"unit": g_row[m], "step_bin": np.minimum((step[m] - 99) // 4000, 4),
            "act1000_q": np.searchsorted(np.quantile(AT[m, 7], [0.2, 0.4, 0.6, 0.8]), AT[m, 7], side="right"),
            "a7_sentinel": AT[m, 4], "i0_eq_i1": AT[m, 3], "i0_price_changed": AT[m, 0],
            "abs_y_bin": np.searchsorted([0.5, 1.0, 1.5, 2.0], np.abs(Y[m, k]), side="right")}
    for bn, key in bins.items():
        d = {}
        for v in np.unique(key):
            mm = key == v
            d[str(int(v))] = {"row_share": round(float(mm.mean()), 4), "weight_share": round(float(w[mm].sum() / w.sum()), 4),
                              "err_share": round(float(e2[mm].sum() / e2.sum()), 4),
                              "r2_within": round(float(1 - e2[mm].sum() / max(v2[mm].sum(), 1e-12)), 4)}
        conc.setdefault(bn, {})[f"t{k}"] = d
res["error_concentration_lgb_w"] = conc
# within-subset WP by unit group & activity quintile
res["S_by_unit"] = {str(UL[g]): S(p0, g_row == g) for g in range(4)}
q = np.quantile(AT[isA, 7], [0.2, 0.4, 0.6, 0.8]); aq = np.searchsorted(q, AT[:, 7], side="right")
res["S_by_activity1000_quintile"] = {str(v): S(p0, aq == v) for v in range(5)}
json.dump(res, open(f"{OUT}/metric_response.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("subsets",)}, indent=1)[:12000])
print("elapsed", time.time() - t_)
