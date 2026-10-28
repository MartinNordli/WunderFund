"""hft-2 stage-1 CPU probe: supervised move decoder from code transitions (rows s-1, s only).

Fit on 500 train sequences from folds 1-4, evaluate on 200 held-out fold-0 sequences (the first 256 fold-0
sequences are the GRU's internal val; these 200 are taken from them, they are unseen by the decoder fit).
Labels (train only): on i0 price-change steps, dk0 = k0[s]-k0[s-1], dk1 = k1[s]-k1[s-1] with k = t/u
(u = per-sequence tick unit = min nonzero |t|). Move class = clip(dk1-dk0, -4, 4), spread class =
clip(dk0+dk1, -2, 2). Reports sign accuracy / AUC of the decoded move against sign(dk1-dk0) on held-out
price-change rows with dk1 != dk0, plus within-sequence corr of decoded event-time momentum with d.
Output: $WF_RUN_DIR/logs/probe_decoder.json
"""
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.data import load_split
from src.hft2 import (MOVE_K, SPREAD_K, Decoder, decoder_inputs, event_mask, I0_COLS, I1_COLS,
                      move_labels)

torch.set_num_threads(8)
OUT = os.environ.get("WF_RUN_DIR", "runs/agg-hft2-1")
t_ = time.time()
tr = load_split("train")
X, Y, folds = tr["X"], tr["y"], tr["folds"]
rng = np.random.default_rng(0)
f0 = np.where(folds == 0)[0]
fit_idx = np.sort(rng.choice(np.where(folds != 0)[0], 500, replace=False))
ev_idx = np.sort(rng.choice(f0[:256], 200, replace=False))


def collect(idx):
    F, M, S, SEQ = [], [], [], []
    for s in idx:
        x = np.asarray(X[s], np.float32)
        y = np.asarray(Y[s], np.float64)
        ev = event_mask(x, I0_COLS)
        dk0, dk1 = move_labels(y)
        F.append(decoder_inputs(x[1:][ev[1:]], x[:-1][ev[1:]], I0_COLS))
        M.append((dk1 - dk0)[ev[1:]]); S.append((dk0 + dk1)[ev[1:]]); SEQ.append(np.full(ev[1:].sum(), s))
    return np.concatenate(F), np.concatenate(M), np.concatenate(S), np.concatenate(SEQ)


Ff, Mf, Sf, _ = collect(fit_idx)
Fe, Me, Se, SEQe = collect(ev_idx)
res = {"n_fit_events": int(len(Ff)), "n_eval_events": int(len(Fe)), "load_s": time.time() - t_}
vals, cnts = np.unique(np.clip(Mf, -6, 6), return_counts=True)
res["dist_dk1_minus_dk0"] = {int(v): round(float(c / cnts.sum()), 4) for v, c in zip(vals, cnts)}
vals, cnts = np.unique(np.clip(Sf, -4, 4), return_counts=True)
res["dist_dk0_plus_dk1"] = {int(v): round(float(c / cnts.sum()), 4) for v, c in zip(vals, cnts)}
print(res, flush=True)

dec = Decoder()
mean, std = Ff.mean(0), Ff.std(0) + 1e-3
dec.set_norm(mean, std)
ym = torch.from_numpy(np.clip(Mf, -MOVE_K, MOVE_K).astype(np.int64) + MOVE_K)
ys = torch.from_numpy(np.clip(Sf, -SPREAD_K, SPREAD_K).astype(np.int64) + SPREAD_K)
xf = torch.from_numpy(Ff)
opt = torch.optim.AdamW(dec.parameters(), lr=2e-3, weight_decay=1e-4)
xe = torch.from_numpy(Fe)
lab = Me != 0
hist = []
for ep in range(6):
    perm = torch.randperm(len(xf))
    dec.train()
    tot = 0.0
    for i in range(0, len(perm), 4096):
        b = perm[i:i + 4096]
        lm, ls = dec(xf[b])
        loss = torch.nn.functional.cross_entropy(lm, ym[b]) + torch.nn.functional.cross_entropy(ls, ys[b])
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item() * len(b)
    for g in opt.param_groups:
        g["lr"] *= 0.6
    dec.eval()
    with torch.no_grad():
        em, es = dec.expected(xe)
    em = em.numpy()
    rec = {"epoch": ep, "train_loss": tot / len(xf), "auc_sign": float(roc_auc_score(Me[lab] > 0, em[lab])),
           "sign_acc": float(np.mean(np.sign(em[lab]) == np.sign(Me[lab]))),
           "corr_move": float(np.corrcoef(em, np.clip(Me, -MOVE_K, MOVE_K))[0, 1]),
           "corr_spread": float(np.corrcoef(es.numpy(), np.clip(Se, -SPREAD_K, SPREAD_K))[0, 1]),
           "sec": time.time() - t_}
    hist.append(rec)
    print(rec, flush=True)
res["train_hist"] = hist
res["share_eval_events_with_move"] = float(lab.mean())
# balanced accuracy on the subset of confident decodes
for q in (0.5, 0.8):
    thr = np.quantile(np.abs(em[lab]), q)
    m = np.abs(em[lab]) >= thr
    res[f"sign_acc_top{int(100 - 100 * q)}pct_conf"] = float(np.mean(np.sign(em[lab][m]) == np.sign(Me[lab][m])))

# LightGBM reference on the same inputs (upper-ish bound for a 2-row decoder)
try:
    import lightgbm as lgb
    lm_ = Mf != 0
    sub = np.where(lm_)[0][:600000]
    g = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=127, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.5, verbose=-1, n_jobs=8)
    g.fit(Ff[sub], Mf[sub] > 0)
    pg = g.predict_proba(Fe[lab])[:, 1]
    res["lgb_auc_sign"] = float(roc_auc_score(Me[lab] > 0, pg))
    print("lgb auc", res["lgb_auc_sign"], flush=True)
except Exception as e:  # noqa
    res["lgb_error"] = repr(e)

# event-time momentum vs d (within-sequence corr), decoded vs oracle path
corr = {k: [] for k in ("dec_mom4", "orc_mom4", "dec_mom1", "orc_mom1", "dec_mom16", "orc_mom16")}
pooled = {k: [[], []] for k in corr}
dec.eval()
for s in ev_idx:
    x = np.asarray(X[s], np.float32)
    y = np.asarray(Y[s], np.float64)
    ev = event_mask(x, I0_COLS)
    dk0, dk1 = move_labels(y)
    with torch.no_grad():
        m_dec = np.zeros(len(x)); m_dec[1:][ev[1:]] = dec.expected(torch.from_numpy(
            decoder_inputs(x[1:][ev[1:]], x[:-1][ev[1:]], I0_COLS)))[0].numpy() / 2
    m_orc = np.zeros(len(x)); m_orc[1:][ev[1:]] = (dk1 - dk0)[ev[1:]] / 2
    u = np.abs(y[y != 0]).min()
    d = (y[:, 0] - y[:, 1]) / 2 / u
    for name, mv in (("dec", m_dec), ("orc", m_orc)):
        for n in (1, 4, 16):
            cs = np.cumsum(mv)
            e = np.cumsum(ev)  # event count up to t (ev[0] is False)
            evpos = np.r_[0, np.where(ev)[0]]
            cpath = np.r_[0.0, cs[ev]]
            mom = cpath[e] - cpath[np.maximum(e - n, 0)]
            a, b = mom[99:], d[99:]
            if a.std() > 0:
                corr[f"{name}_mom{n}"].append(float(np.corrcoef(a, b)[0, 1]))
            pooled[f"{name}_mom{n}"][0].append(a - a.mean()); pooled[f"{name}_mom{n}"][1].append(b - b.mean())
res["within_seq_corr_mean"] = {k: float(np.mean(v)) for k, v in corr.items()}
res["within_seq_corr_pooled_demeaned"] = {k: float(np.corrcoef(np.concatenate(v[0]), np.concatenate(v[1]))[0, 1])
                                          for k, v in pooled.items()}

# decoder on i1 transitions (no labels): distribution of decoded moves, and i1-vs-i0 sanity
e1 = []
for s in ev_idx[:50]:
    x = np.asarray(X[s], np.float32)
    ev1 = event_mask(x, I1_COLS)
    with torch.no_grad():
        e1.append(dec.expected(torch.from_numpy(decoder_inputs(x[1:][ev1[1:]], x[:-1][ev1[1:]], I1_COLS)))[0].numpy())
e1 = np.concatenate(e1)
res["i1_decoded_move_quantiles"] = [float(v) for v in np.quantile(e1, [0.05, 0.25, 0.5, 0.75, 0.95])]
res["i0_decoded_move_quantiles"] = [float(v) for v in np.quantile(em, [0.05, 0.25, 0.5, 0.75, 0.95])]
res["total_s"] = time.time() - t_
os.makedirs(f"{OUT}/logs", exist_ok=True)
torch.save(dec.state_dict(), f"{OUT}/logs/probe_decoder.pt")
json.dump(res, open(f"{OUT}/logs/probe_decoder.json", "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)
