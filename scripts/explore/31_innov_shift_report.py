"""Analyse runs/anomaly/innov_shift_acc.npz (from 30_innov_shift.py). Features + predictions only; the only labels
read are train_y of the 600 sampled train sequences (their unit group, to fit the search unit-group classifier).
Writes $WF_RUN_DIR/innov_shift.json and the row-level train-vs-vault booster $WF_RUN_DIR/innov_adv.txt.
"""
import json, os, sys
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

REPO = os.environ.get("WF_REPO", ".")
D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
Z = dict(np.load(f"{OUT}/innov_shift_acc.npz"))
META = json.load(open(f"{D}/meta.json"))
FN = META["features"]
K = json.load(open(f"{REPO}/runs/xo-gm1-sig4-1/submission/input_constants.json"))
PHI = np.array(K["phi"]); INV = np.array(K["inv_sigma"]); C = np.array(K["c"])
MODELS = list(Z["models"]); MI = {m: j + 1 for j, m in enumerate(MODELS)}  # +1: column 0 of the Gram is the constant
UL = np.array([0.12543, 0.24133, 0.46854, 0.65687])
GRP = {"i0_p": range(0, 22), "i0_v": range(22, 44), "i0_dp": range(44, 48), "i0_dv": range(48, 52),
       "i1_p": range(52, 74), "i1_v": range(74, 96), "i1_dp": range(96, 100), "i1_dv": range(100, 104), "a": range(104, 112)}
R = {}
r4 = lambda v: float(np.round(v, 4))


def colstats(s):
    n = Z[f"{s}_n"].sum()
    e_m = Z[f"{s}_e_s"].sum(0) / n; e_v = Z[f"{s}_e_q"].sum(0) / n - e_m ** 2
    nl = n - len(Z[f"{s}_n"])
    e_ac = (Z[f"{s}_e_l1"].sum(0) / nl - e_m ** 2) / e_v
    x_m = Z[f"{s}_x_s"].sum(0) / n; x_v = Z[f"{s}_x_q"].sum(0) / n - x_m ** 2
    x_ac = (Z[f"{s}_x_l1"].sum(0) / nl - x_m ** 2) / x_v
    nch = Z[f"{s}_n_ch"].sum(0)
    ech_m = Z[f"{s}_e_ch_s"].sum(0) / np.maximum(nch, 1); ech_q = Z[f"{s}_e_ch_q"].sum(0) / np.maximum(nch, 1)
    nst = n - nch
    est_m = (Z[f"{s}_e_s"].sum(0) - Z[f"{s}_e_ch_s"].sum(0)) / np.maximum(nst, 1)
    est_q = (Z[f"{s}_e_q"].sum(0) - Z[f"{s}_e_ch_q"].sum(0)) / np.maximum(nst, 1)
    return dict(n=n, e_m=e_m, e_sd=np.sqrt(e_v), e_ac=e_ac, clip=Z[f"{s}_e_clip"].sum(0) / n,
                x_m=x_m, x_sd=np.sqrt(x_v), x_ac=x_ac, ch=nch / n, e_ms_ch=ech_q, e_ms_stale=est_q,
                e_m_stale=est_m, e_sd_stale=np.sqrt(np.maximum(est_q - est_m ** 2, 0)),
                share_stale_e2=(est_q * nst) / (Z[f"{s}_e_q"].sum(0)),
                bits=Z[f"{s}_bits"].sum(0) / n, h_x=Z[f"{s}_h_x"].sum(0), h_e=Z[f"{s}_h_e"].sum(0),
                ncl=Z[f"{s}_ncl_hist"].sum(0) / n, act=Z[f"{s}_act_hist"].sum(0) / n)


def ks(h1, h2):
    c1 = np.cumsum(h1, 1) / h1.sum(1, keepdims=True); c2 = np.cumsum(h2, 1) / h2.sum(1, keepdims=True)
    return np.abs(c1 - c2).max(1)


S = {s: colstats(s) for s in ("train", "search", "vault")}
tr, va, se = S["train"], S["vault"], S["search"]
# ---------- Q1: per-column shift of e vs x ----------
cols = []
for j in range(112):
    cols.append({"col": FN[j], "phi": r4(PHI[j]), "stale_gain": r4((1 - PHI[j]) * INV[j]),
                 "e_sd": [r4(tr["e_sd"][j]), r4(se["e_sd"][j]), r4(va["e_sd"][j])],
                 "e_sd_ratio_v": r4(va["e_sd"][j] / tr["e_sd"][j]),
                 "e_smd_v": r4((va["e_m"][j] - tr["e_m"][j]) / tr["e_sd"][j]),
                 "x_smd_v": r4((va["x_m"][j] - tr["x_m"][j]) / tr["x_sd"][j]),
                 "x_sd_ratio_v": r4(va["x_sd"][j] / tr["x_sd"][j]),
                 "clip": [float(np.round(tr["clip"][j], 5)), float(np.round(se["clip"][j], 5)), float(np.round(va["clip"][j], 5))],
                 "e_ac1": [r4(tr["e_ac"][j]), r4(se["e_ac"][j]), r4(va["e_ac"][j])],
                 "ch_rate": [r4(tr["ch"][j]), r4(se["ch"][j]), r4(va["ch"][j])],
                 "e_rms_stale": [r4(np.sqrt(tr["e_ms_stale"][j])), r4(np.sqrt(va["e_ms_stale"][j]))],
                 "e_rms_change": [r4(np.sqrt(tr["e_ms_ch"][j])), r4(np.sqrt(va["e_ms_ch"][j]))],
                 "share_e2_on_stale_rows": [r4(tr["share_stale_e2"][j]), r4(va["share_stale_e2"][j])],
                 "ks_e_v": r4(ks(tr["h_e"][j:j + 1], va["h_e"][j:j + 1])[0]),
                 "ks_x_v": r4(ks(tr["h_x"][j:j + 1], va["h_x"][j:j + 1])[0]),
                 "ks_e_s": r4(ks(tr["h_e"][j:j + 1], se["h_e"][j:j + 1])[0])})
R["columns"] = cols
R["groups"] = {}
for g, ix in GRP.items():
    ix = list(ix)
    R["groups"][g] = {k: r4(np.mean([abs(c[k]) if k.endswith("smd_v") else c[k] for c in [cols[j] for j in ix]]))
                      for k in ("e_sd_ratio_v", "e_smd_v", "x_smd_v", "ks_e_v", "ks_x_v", "ks_e_s", "stale_gain")}
    R["groups"][g]["clip_tr_se_va"] = [float(np.round(np.mean([cols[j]["clip"][i] for j in ix]), 5)) for i in range(3)]
    R["groups"][g]["e_ac1_tr_va"] = [r4(np.mean([cols[j]["e_ac1"][i] for j in ix])) for i in (0, 2)]
    R["groups"][g]["share_e2_stale_tr_va"] = [r4(np.mean([cols[j]["share_e2_on_stale_rows"][i] for j in ix])) for i in (0, 1)]
for key in ("e_sd_ratio_v", "ks_e_v", "e_smd_v"):
    o = np.argsort([-abs(c[key]) for c in cols])[:12]
    R[f"top_{key}"] = [(cols[j]["col"], cols[j][key], cols[j]["x_smd_v"], cols[j]["ks_x_v"]) for j in o]
R["bits_rate_tr_se_va"] = [[r4(v) for v in S[s]["bits"]] for s in ("train", "search", "vault")]
R["nclip_rowshare_bins_0_1_2-3_4-7_8+"] = {s: [r4(v) for v in S[s]["ncl"]] for s in S}
R["act_rowshare_bins_0-49_50-99_100-199_200-399_400+"] = {s: [r4(v) for v in S[s]["act"]] for s in S}
R["mean_clipped_cols_per_row"] = {s: r4(S[s]["clip"].sum()) for s in S}
R["e_total_ms"] = {s: r4((S[s]["e_sd"] ** 2 + S[s]["e_m"] ** 2).mean()) for s in S}

# ---------- unit group: vault (saved classifier output), search (classifier fit on the 600 train seqs) ----------
Ytr = np.load(f"{D}/train_y.npy", mmap_mode="r")
gtr = []
for i in Z["train_idx"]:
    y = np.asarray(Ytr[i, 99:, 0]); nz = np.abs(y[y != 0]); gtr.append(int(np.abs(nz.min() - UL).argmin()))
gtr = np.array(gtr)
clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, colsample_bytree=0.5, n_jobs=4, verbose=-1)
cvp = np.zeros(len(gtr), int); fo = np.arange(len(gtr)) % 5
for f in range(5):
    clf.fit(Z["train_summ"][fo != f], gtr[fo != f]); cvp[fo == f] = clf.predict(Z["train_summ"][fo == f])
clf.fit(Z["train_summ"], gtr)
gse = clf.predict(Z["search_summ"]); gva = np.load(f"{OUT}/vault_pred_group.npy")
gva2 = clf.predict(Z["vault_summ"])
R["unit_clf"] = {"cv_acc_train600": r4((cvp == gtr).mean()), "agree_with_saved_vault_groups": r4((gva2 == gva).mean()),
                 "search_mix": [r4((gse == g).mean()) for g in range(4)], "vault_mix": [r4((gva == g).mean()) for g in range(4)]}
GROUPS = {"search": gse, "vault": gva}

# ---------- Q2: prediction divergence from Gram matrices ----------
PAIRS = {"inn_s2": ("xo-gm1-sig4-1", "cons-gm1-1"), "inn_s0": ("rev-xo-s0", "rev-gm1-s0"), "inn_s1": ("rev-xo-s1", "rev-gm1-s1"),
         "inn_mse_s2": ("cons-sig4-1", "baseline-gru-v2-s2"), "inn_ep6_s2": ("cons-ep6-1", "cons-gm1-1"),
         "wmse_s2": ("cons-gm1-1", "baseline-gru-v2-s2"), "wmse_s0": ("rev-gm1-s0", "baseline-gru-v2-s0"),
         "wmse_s1": ("rev-gm1-s1", "baseline-gru-v2-s1"),
         "seed_gm1_02": ("rev-gm1-s0", "cons-gm1-1"), "seed_xo_02": ("rev-xo-s0", "xo-gm1-sig4-1"),
         "seed_base_02": ("baseline-gru-v2-s0", "baseline-gru-v2-s2"), "ep6_vs_ep8_s2": ("cons-ep6-1", "xo-gm1-sig4-1")}
XCONS = {"inn_s2~inn_s0": ("inn_s2", "inn_s0"), "inn_s2~inn_s1": ("inn_s2", "inn_s1"), "inn_s0~inn_s1": ("inn_s0", "inn_s1"),
         "inn_s2~inn_mse_s2": ("inn_s2", "inn_mse_s2"),
         "wmse_s2~wmse_s0": ("wmse_s2", "wmse_s0"), "wmse_s2~wmse_s1": ("wmse_s2", "wmse_s1"), "wmse_s0~wmse_s1": ("wmse_s0", "wmse_s1")}


def cov(G):
    n = G[0, 0]; m = G[0] / n
    return G / n - np.outer(m, m), m


def lin(Cv, a, b):
    """variance-covariance of linear contrasts given as dicts {model: coef}."""
    va = np.zeros(Cv.shape[0]); vb = np.zeros(Cv.shape[0])
    for k, c in a.items(): va[MI[k]] += c
    for k, c in b.items(): vb[MI[k]] += c
    return va @ Cv @ vb


def pairstats(G):
    """G [2, M+1, M+1] -> dict of stats averaged over t0/t1."""
    out = {}
    for nm, (a, b) in PAIRS.items():
        vals = []
        for k in range(2):
            Cv, m = cov(G[k])
            d = {a: 1, b: -1}
            sd_b = np.sqrt(Cv[MI[b], MI[b]]); sd_a = np.sqrt(Cv[MI[a], MI[a]])
            vals.append([Cv[MI[a], MI[b]] / sd_a / sd_b, sd_a / sd_b, np.sqrt(lin(Cv, d, d)) / sd_b, m[MI[a]] - m[MI[b]], sd_b])
        v = np.mean(vals, 0)
        out[nm] = {"corr": r4(v[0]), "sd_ratio": r4(v[1]), "delta_sd_rel": r4(v[2]), "mean_shift": r4(v[3]), "sd_parent": r4(v[4])}
    for nm, (p, q) in XCONS.items():
        vals = []
        for k in range(2):
            Cv, _ = cov(G[k])
            a = {PAIRS[p][0]: 1, PAIRS[p][1]: -1}; b = {PAIRS[q][0]: 1, PAIRS[q][1]: -1}
            vals.append(lin(Cv, a, b) / np.sqrt(lin(Cv, a, a) * lin(Cv, b, b)))
        out[nm] = r4(np.mean(vals))
    return out


Q2 = {}
for s in ("search", "vault"):
    Ga, Gact, Gncl, Gw = Z[f"{s}_G_all"], Z[f"{s}_G_act"], Z[f"{s}_G_ncl"], Z[f"{s}_G_w"]
    q = {"all": pairstats(Ga.sum(0))}
    for g in range(4):
        sel = GROUPS[s] == g
        q[f"unit_{UL[g]}"] = pairstats(Ga[sel].sum(0))
    for b, nm in enumerate(["0-49", "50-99", "100-199", "200-399", "400+"]):
        q[f"act_{nm}"] = pairstats(Gact[:, b].sum(0))
    for b, nm in enumerate(["0", "1", "2-3", "4-7", "8+"]):
        if Gncl[:, b, 0, 0, 0].sum() > 1000:
            q[f"nclip_{nm}"] = pairstats(Gncl[:, b].sum(0))
    wn = ["official_mask"] if s == "vault" else ["gA_soft", "emulated_mask_v2"]
    for j, nm in enumerate(wn):
        q[nm] = pairstats(Gw[:, j].sum(0))
    if s == "vault":
        q["unscored"] = pairstats(Ga.sum(0) - Gw[:, 0].sum(0))
    # sequence-level activity tercile (i0 price-change rate)
    rate = Z[f"{s}_bits"][:, 0] / Z[f"{s}_n"]
    Q2[s] = q
    Q2[f"{s}_rate_quantiles"] = [r4(v) for v in np.quantile(rate, [.1, .25, .5, .75, .9])]
# common sequence-rate bins (train-like edges from search) for both splits
edges = np.quantile(Z["search_bits"][:, 0] / Z["search_n"], [0, 1 / 3, 2 / 3, 1.0])
edges[0] = 0; edges[-1] = 1.0001
for s in ("search", "vault"):
    rate = Z[f"{s}_bits"][:, 0] / Z[f"{s}_n"]
    b = np.clip(np.searchsorted(edges, rate, side="right") - 1, 0, 2)
    for t in range(3):
        if (b == t).sum() > 20:
            Q2[s][f"seqrate_tercile{t}"] = dict(pairstats(Z[f"{s}_G_all"][b == t].sum(0)), n_seq=int((b == t).sum()))
R["seqrate_edges"] = [r4(v) for v in edges]
R["Q2"] = Q2
# |e_j| vs squared delta co-moments
for nm in ("inn", "seed"):
    for s in ("search", "vault"):
        co = Z[f"{s}_co_{nm}"].sum(0)  # [5, 112]: sum d2, sum d4, sum |e|, sum e2, sum |e| d2
        n = Z[f"{s}_n"].sum()
        md, vd = co[0] / n, co[1] / n - (co[0] / n) ** 2
        me, ve = co[2] / n, co[3] / n - (co[2] / n) ** 2
        cr = (co[4] / n - md * me) / np.sqrt(vd * ve)
        o = np.argsort(-cr)[:10]
        R[f"corr_abs_e_vs_delta2_{nm}_{s}"] = {"mean_delta2": float(md[0]), "top": [(FN[j], r4(cr[j])) for j in o],
                                               "by_group": {g: r4(np.mean(cr[list(ix)])) for g, ix in GRP.items()}}

# ---------- row-level adversarial train vs vault by input block ----------
A, B = Z["train_rows"], Z["vault_rows"]
nper = len(np.arange(99, 20000, 50))
sa = np.repeat(np.arange(len(A) // nper), nper); sb = np.repeat(np.arange(len(B) // nper), nper)
Xr = np.vstack([A, B]); yr = np.r_[np.zeros(len(A)), np.ones(len(B))]
half = np.r_[sa % 2, sb % 2]
blocks = {"x": slice(0, 112), "e": slice(112, 224), "bits_act": slice(224, 228), "x_e_bits_act": slice(0, 228)}
R["row_adv_auc"] = {}
for nm, sl in blocks.items():
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.5, subsample_freq=1,
                           colsample_bytree=0.5, n_jobs=4, verbose=-1)
    m.fit(Xr[half == 0, sl], yr[half == 0])
    R["row_adv_auc"][nm] = r4(roc_auc_score(yr[half == 1], m.predict_proba(Xr[half == 1, sl])[:, 1]))
    if nm == "x_e_bits_act":
        imp = m.booster_.feature_importance("gain"); imp = imp / imp.sum()
        names = FN + [f"e_{f}" for f in FN] + ["bit_i0p", "bit_i1p", "bit_i0trade", "act1000"]
        o = np.argsort(-imp)[:15]
        R["row_adv_top_gain"] = [(names[j], r4(imp[j])) for j in o]
        R["row_adv_gain_share_e"] = r4(imp[112:224].sum())
# innovation-only vs x-only on stale-free rows? fit the deployable density-ratio model on all rows (x, e, bits, act)
m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.5, subsample_freq=1,
                       colsample_bytree=0.5, n_jobs=4, verbose=-1)
m.fit(Xr, yr)
m.booster_.save_model(f"{OUT}/innov_adv.txt")
json.dump(R, open(f"{OUT}/innov_shift.json", "w"), indent=1)
print(json.dumps({k: R[k] for k in ("groups", "top_e_sd_ratio_v", "top_ks_e_v", "bits_rate_tr_se_va", "nclip_rowshare_bins_0_1_2-3_4-7_8+",
                                     "mean_clipped_cols_per_row", "unit_clf", "row_adv_auc", "row_adv_gain_share_e", "row_adv_top_gain")}, indent=None))
for s in ("search", "vault"):
    print(s, json.dumps(Q2[s]["all"]))
