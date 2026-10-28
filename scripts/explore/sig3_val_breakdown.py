"""Internal-val breakdown (256 fold-0 train seqs, train labels only): con-sig3-1 vs parent cons-gm1-2.
Adapted from agg-sig2-1's sig2_val_breakdown.py (commit 54a5185); only the run ids changed.
WP overall, by activity quintile (i0 price-change count over the last 1000 steps, I-6) and by steps
since the last i0 price change (I-9). Paired sequence-bootstrap SE on the overall diff.
Also a vault-activity-reweighted WP: internal-val rows reweighted so their activity-quintile mix
matches vault's (computed from vault features only, columns 0-21; no vault labels). CPU by default
(WF_DEVICE=cuda to use a GPU)."""
import json
import os

import numpy as np
import torch

from src.data import load_split
from src.main import split_indices
from src.models import get
from src.train import predict

DEV = os.environ.get("WF_DEVICE", "cpu")
torch.set_num_threads(int(os.environ.get("WF_THREADS", "8")))
R = "/cluster/home/martnal/WunderFund/runs"
tr = load_split("train")
cfg_c = json.load(open(f"{R}/con-sig3-1/config.json"))
cfg_p = json.load(open(f"{R}/cons-gm1-2/config.json"))
_, val = split_indices(cfg_c, tr["folds"])
val = np.sort(val)
X = tr["X"]
Y = np.clip(np.asarray(tr["y"][val], dtype=np.float64), -2, 2)[:, 99:]
P = {}
for name, cfg in (("parent", cfg_p), ("child", cfg_c)):
    m = get(cfg["model"]).build(cfg)
    m.load_state_dict(torch.load(f"{R}/{'cons-gm1-2' if name == 'parent' else 'con-sig3-1'}/ckpt/model.pt", map_location="cpu"))
    P[name] = np.clip(predict(m.to(DEV), X, val, device=DEV).astype(np.float64), -2, 2)[:, 99:]
xv = np.asarray(X[val][:, :, :22])
ch = np.concatenate([np.zeros((len(val), 1), bool), (xv[:, 1:] != xv[:, :-1]).any(-1)], 1)
c = np.cumsum(ch, 1)
act = (c - np.concatenate([np.zeros((len(val), 1000)), c[:, :-1000]], 1))[:, 99:]
last = np.zeros_like(c)
idx = np.where(ch, np.arange(ch.shape[1])[None], 0)
last = np.maximum.accumulate(idx, 1)
since = (np.arange(ch.shape[1])[None] - last)[:, 99:]


def wp(y, p, f=None):
    out = []
    for k in range(2):
        yy, pp = y[..., k].ravel(), p[..., k].ravel()
        w = np.abs(yy) if f is None else np.abs(yy) * f.ravel()
        if w.sum() == 0:
            return float("nan")
        ym, pm = (w * yy).sum() / w.sum(), (w * pp).sum() / w.sum()
        out.append((w * (yy - ym) * (pp - pm)).sum() / np.sqrt((w * (yy - ym) ** 2).sum() * (w * (pp - pm) ** 2).sum()))
    return float(np.mean(out))


res = {"overall": {n: wp(Y, P[n]) for n in P}}
q = np.quantile(act, [0.2, 0.4, 0.6, 0.8])
qa = np.digitize(act, q)
for i in range(5):
    m_ = qa == i
    res[f"act_q{i}"] = {n: wp(Y[m_], P[n][m_]) for n in P}
for lo, hi in ((0, 1), (1, 5), (5, 30), (30, 100), (100, 10**9)):
    m_ = (since >= lo) & (since < hi)
    res[f"since_{lo}_{hi}"] = {n: wp(Y[m_], P[n][m_]) for n in P} | {"share": float(m_.mean())}
# Vault activity mix over rows 99+ (features only), on the internal-val quintile edges.
Xv = load_split("vault")["X"]
hv = np.zeros(5)
for i in range(0, len(Xv), 64):
    xb = np.asarray(Xv[i:i + 64, :, :22])
    cb = np.cumsum(np.concatenate([np.zeros((len(xb), 1), bool), (xb[:, 1:] != xb[:, :-1]).any(-1)], 1), 1)
    ab = (cb - np.concatenate([np.zeros((len(xb), 1000)), cb[:, :-1000]], 1))[:, 99:]
    hv += np.bincount(np.digitize(ab, q).ravel(), minlength=5)
hv /= hv.sum()
hval = np.bincount(qa.ravel(), minlength=5) / qa.size
fw = (hv / hval)[qa]
res["vault_act_reweighted"] = {n: wp(Y, P[n], fw) for n in P} | {"vault_quintile_share": hv.tolist()}
res["act_edges"] = {"q20_40_60_80": q.tolist(), "child": float("nan"), "parent": float("nan")}
rng = np.random.default_rng(0)
diffs = []
for _ in range(200):
    s = rng.integers(0, len(val), len(val))
    diffs.append(wp(Y[s], P["child"][s]) - wp(Y[s], P["parent"][s]))
res["overall"]["diff"] = res["overall"]["child"] - res["overall"]["parent"]
res["overall"]["boot_se"] = float(np.std(diffs))
for k, v in res.items():
    if "diff" not in v:
        v["diff"] = v["child"] - v["parent"]
print(json.dumps(res, indent=1))
json.dump(res, open(f"{R}/con-sig3-1/logs/val_breakdown.json", "w"), indent=1)
