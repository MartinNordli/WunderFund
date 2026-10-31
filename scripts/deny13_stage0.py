"""deny-13 stage 0 (CPU only): episodic-cache gate on the 256 internal-val train seqs of cons-level-1.

(a) share of required rows (s >= 99) whose fine key has >= 5 matured visits;
(b) partial correlation of each cache feature with t0 / t1 after regressing out [1, p0, p1] (GRU preds);
(c) cross-fitted (2-fold over sequences) all-rows WP of a linear readout [1, p0, p1, cache feats] vs the
    GRU alone and vs the GRU-only recalibration [1, p0, p1].
Writes $WF_RUN_DIR/logs/stage0.json; caches GRU val preds and the decoder in $WF_RUN_DIR/cache/.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from src import models  # noqa: E402
from src.data import WARMUP, load_split  # noqa: E402
from src.epcache import (HORIZONS, decode_moves, event_mask, feature_names, fit_decoder, move_labels,  # noqa: E402
                         seq_features)
from src.train import predict, weighted_pearson_np  # noqa: E402

torch.set_num_threads(4)
RUN = Path(os.environ["WF_RUN_DIR"])
PARENT = Path(os.environ["WF_REPO"]) / "runs" / "cons-level-1"
(RUN / "cache").mkdir(exist_ok=True)
t_ = time.time()
res = {}

tr = load_split("train")
X, Y, folds = tr["X"], tr["y"], tr["folds"]
idx = np.arange(len(folds))
val = idx[folds == 0][:256]

# GRU val preds (cons-level-1 checkpoint, CPU)
pp = RUN / "cache" / "val_preds.npy"
if pp.exists():
    P = np.load(pp)
else:
    cfg = json.loads((PARENT / "config.json").read_text())
    m = models.get(cfg["model"]).build(cfg)
    m.load_state_dict(torch.load(PARENT / "ckpt" / "model.pt", map_location="cpu"))
    P = predict(m, X, val, batch_size=64, device="cpu")
    np.save(pp, P)
print("val preds", P.shape, f"{time.time() - t_:.0f}s", flush=True)

# decoder fit on 300 fold-1..4 train seqs (disjoint from val and from nothing else needed)
rng = np.random.default_rng(0)
dec_idx = np.sort(rng.choice(idx[folds != 0], 300, replace=False))
w, b, A, t = fit_decoder(X, Y, dec_idx)
np.savez(RUN / "cache" / "decoder.npz", w=w, b=b, dec_idx=dec_idx)
pred_fit = A @ w + b
res["decoder"] = {"n_events": int(len(t)), "corr_fit": float(np.corrcoef(pred_fit, t)[0, 1]),
                  "sign_acc_fit": float(np.mean(np.sign(pred_fit[t != 0]) == np.sign(t[t != 0])))}
# held-out decoder sanity on 50 val seqs
hp, ht = [], []
for s in val[:50]:
    x = np.asarray(X[s], np.float64)
    ev = event_mask(x, 0)
    dk0, dk1 = move_labels(Y[s])
    m0, _, _ = decode_moves(x, w, b)
    hp.append(m0[1:][ev[1:]]); ht.append((np.clip(dk1 - dk0, -4, 4) / 2)[ev[1:]])
hp, ht = np.concatenate(hp), np.concatenate(ht)
res["decoder"]["corr_val"] = float(np.corrcoef(hp, ht)[0, 1])
res["decoder"]["sign_acc_val"] = float(np.mean(np.sign(hp[ht != 0]) == np.sign(ht[ht != 0])))
print(res, flush=True)

# features
names = feature_names()
nF = len(names)
R = 20000 - WARMUP
F = np.zeros((len(val), R, nF), np.float32)
yv = np.zeros((len(val), R, 2), np.float32)
fs = time.time()
for i, s in enumerate(val):
    F[i] = seq_features(np.asarray(X[s]), w, b)[WARMUP:]
    yv[i] = np.asarray(Y[s])[WARMUP:]
    if i % 32 == 0:
        print("feat", i, f"{time.time() - fs:.0f}s", flush=True)
res["feat_s_per_seq"] = (time.time() - fs) / len(val)
pv = P[:, WARMUP:]
assert np.isfinite(yv).all()

# (a) revisit share
lc_f, lc_c = names.index("fine_lcount"), names.index("coarse_lcount")
cnt_f = np.expm1(F[..., lc_f])
cnt_c = np.expm1(F[..., lc_c])
res["a_share_fine_ge5"] = float(np.mean(cnt_f >= 5 - 1e-3))
res["a_share_fine_ge1"] = float(np.mean(cnt_f >= 1 - 1e-3))
res["a_share_coarse_ge5"] = float(np.mean(cnt_c >= 5 - 1e-3))
res["a_median_fine_count"] = float(np.median(cnt_f))
print({k: v for k, v in res.items() if k.startswith("a_")}, flush=True)

# flatten
yf = np.clip(yv.reshape(-1, 2).astype(np.float64), -2, 2)
pf = pv.reshape(-1, 2).astype(np.float64)
Ff = F.reshape(-1, nF).astype(np.float64)
seq_of = np.repeat(np.arange(len(val)), R)
mu, sd = Ff.mean(0), Ff.std(0) + 1e-9
Fz = (Ff - mu) / sd
B = np.c_[np.ones(len(pf)), pf]


def wls(Z, yk, wk, ridge=1e-6):
    G = (Z * wk[:, None]).T @ Z
    G += ridge * np.trace(G) / len(G) * np.eye(len(G))
    return np.linalg.solve(G, (Z * wk[:, None]).T @ yk)


def resid(Z, v, wk):
    return v - Z @ wls(Z, v, wk)


# (b) partial correlations
pc = {}
for k in range(2):
    yk = yf[:, k]
    wk = np.abs(yk)
    one = np.ones_like(wk)
    ry_w, ry_u = resid(B, yk, wk), resid(B, yk, one)
    for j, n in enumerate(names):
        rf_w, rf_u = resid(B, Fz[:, j], wk), resid(B, Fz[:, j], one)
        cw = float((wk * ry_w * rf_w).sum() / np.sqrt((wk * ry_w ** 2).sum() * (wk * rf_w ** 2).sum()))
        cu = float(np.corrcoef(ry_u, rf_u)[0, 1])
        pc.setdefault(n, {})[f"t{k}"] = {"w": round(cw, 5), "u": round(cu, 5)}
res["b_partial_corr"] = pc
outcome_feats = [n for n in names if "_H" in n]
res["b_max_abs_partial_outcome_w"] = max(abs(pc[n][f"t{k}"]["w"]) for n in outcome_feats for k in range(2))
res["b_max_abs_partial_outcome_u"] = max(abs(pc[n][f"t{k}"]["u"]) for n in outcome_feats for k in range(2))
res["b_max_abs_partial_any_w"] = max(abs(pc[n][f"t{k}"]["w"]) for n in names for k in range(2))
print("b", res["b_max_abs_partial_outcome_w"], res["b_max_abs_partial_outcome_u"], res["b_max_abs_partial_any_w"],
      flush=True)

# (c) cross-fitted readout
fold = np.arange(len(val)) % 2
Zfull = np.c_[B, Fz]
out_full = np.zeros_like(pf)
out_base = np.zeros_like(pf)
coefs = []
for f in range(2):
    trm = fold[seq_of] != f
    tem = ~trm
    for k in range(2):
        wk = np.abs(yf[trm, k])
        c = wls(Zfull[trm], yf[trm, k], wk)
        cb = wls(B[trm], yf[trm, k], wk)
        out_full[tem, k] = Zfull[tem] @ c
        out_base[tem, k] = B[tem] @ cb
        coefs.append(c.tolist())


def wp(p):
    return float(np.mean([weighted_pearson_np(yf[:, k], p[:, k]) for k in range(2)]))


res["c_wp_gru"] = wp(pf)
res["c_wp_gru_recal"] = wp(out_base)
res["c_wp_addon"] = wp(out_full)
res["c_gain_vs_gru"] = res["c_wp_addon"] - res["c_wp_gru"]
res["c_gain_vs_recal"] = res["c_wp_addon"] - res["c_wp_gru_recal"]
# per-fold-half gains (sequence halves) for a rough spread
per = []
for f in range(2):
    m = fold[seq_of] == f
    g = np.mean([weighted_pearson_np(yf[m, k], out_full[m, k]) for k in range(2)]) - \
        np.mean([weighted_pearson_np(yf[m, k], pf[m, k]) for k in range(2)])
    per.append(float(g))
res["c_gain_vs_gru_by_half"] = per
# sequence-bootstrap SE of the gain vs gru, from per-seq sufficient statistics of the pooled WP
def seq_stats(p):
    st = np.zeros((len(val), 2, 6))
    pc_ = np.clip(p, -2, 2)
    for k in range(2):
        y_, q_ = yf[:, k].reshape(len(val), R), pc_[:, k].reshape(len(val), R)
        w_ = np.abs(y_)
        st[:, k] = np.stack([w_.sum(1), (w_ * y_).sum(1), (w_ * q_).sum(1), (w_ * y_ * y_).sum(1),
                             (w_ * q_ * q_).sum(1), (w_ * y_ * q_).sum(1)], 1)
    return st


def wp_stats(S):
    W, Sy, Sq, Syy, Sqq, Syq = S.T
    cov = Syq - Sy * Sq / W
    return float(np.mean(cov / np.sqrt((Syy - Sy ** 2 / W) * (Sqq - Sq ** 2 / W))))


Sa, Sg = seq_stats(out_full), seq_stats(pf)
gseq = []
for b_ in range(1000):
    r = np.random.default_rng(b_).integers(0, len(val), len(val))
    gseq.append(wp_stats(Sa[r].sum(0)) - wp_stats(Sg[r].sum(0)))
res["c_gain_vs_gru_seq_boot_se"] = float(np.std(gseq))
res["c_gain_vs_gru_statcheck"] = wp_stats(Sa.sum(0)) - wp_stats(Sg.sum(0))
# robustness of (c): residual-fit add-on p_k + s * Fz c (GRU coefficient fixed at 1), c by |y|-WLS on
# y_k - p_k over the other half, s in {0.5, 1}; plus an outcome-means-only variant and the cross-fitted
# multivariate partial correlation (weighted corr of the GRU-residualised y with the fitted combination).
sets = {"all": list(range(nF)), "outcome_means": [j for j, n in enumerate(names) if "_H" in n],
        "m0m1_means": [j for j, n in enumerate(names) if "_m0_" in n or "_m1_" in n]}
rob = {}
for sname, cols in sets.items():
    Zs = np.c_[np.ones(len(pf)), Fz[:, cols]]
    corr_ = np.zeros_like(pf)
    for f in range(2):
        trm = fold[seq_of] != f
        tem = ~trm
        for k in range(2):
            c = wls(Zs[trm], yf[trm, k] - pf[trm, k], np.abs(yf[trm, k]))
            corr_[tem, k] = Zs[tem, 1:] @ c[1:]
    for sc in (0.5, 1.0):
        rob[f"{sname}_s{sc}_gain_vs_gru"] = wp(pf + sc * corr_) - res["c_wp_gru"]
    mp = []
    for k in range(2):
        wk = np.abs(yf[:, k])
        ry = resid(B, yf[:, k], wk)
        rc = resid(B, corr_[:, k], wk)
        mp.append(float((wk * ry * rc).sum() / np.sqrt((wk * ry ** 2).sum() * (wk * rc ** 2).sum())))
    rob[f"{sname}_multivar_partial_w"] = mp
res["c_robust"] = rob
print("robust", rob, flush=True)
res["c_coefs_fold_target"] = coefs
res["feature_names"] = names
res["total_s"] = time.time() - t_
print({k: v for k, v in res.items() if k.startswith("c_") and k != "c_coefs_fold_target"}, flush=True)
(RUN / "logs").mkdir(exist_ok=True)
(RUN / "logs" / "stage0.json").write_text(json.dumps(res, indent=1))
print("done", f"{time.time() - t_:.0f}s", flush=True)
