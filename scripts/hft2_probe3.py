"""hft-2 probe, part 3: is the move sign linearly readable from the transition [z_s, z_{s-1}]?
Logistic regression on the decoder inputs (same fit/eval sequences as hft2_probe.py, subsampled).
Output: $WF_RUN_DIR/logs/probe_decoder3.json"""
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.data import load_split
from src.hft2 import I0_COLS, decoder_inputs, event_mask, move_labels

OUT = os.environ.get("WF_RUN_DIR", "runs/agg-hft2-1")
tr = load_split("train")
X, Y, folds = tr["X"], tr["y"], tr["folds"]
rng = np.random.default_rng(0)
f0 = np.where(folds == 0)[0]
fit_idx = np.sort(rng.choice(np.where(folds != 0)[0], 500, replace=False))[:150]
ev_idx = np.sort(rng.choice(f0[:256], 200, replace=False))[:80]


def collect(idx):
    F, M = [], []
    for s in idx:
        x = np.asarray(X[s], np.float32)
        ev = event_mask(x, I0_COLS)[1:]
        dk0, dk1 = move_labels(Y[s])
        F.append(decoder_inputs(x[1:][ev], x[:-1][ev], I0_COLS)); M.append((dk1 - dk0)[ev])
    F, M = np.concatenate(F), np.concatenate(M)
    return F[M != 0], M[M != 0] > 0


Ff, yf = collect(fit_idx)
Fe, ye = collect(ev_idx)
sc = StandardScaler().fit(Ff)
res = {}
for name, cols in (("diff_only", slice(104, 156)), ("cur_prev_diff", slice(0, 156))):
    lr = LogisticRegression(max_iter=300, C=1.0).fit(sc.transform(Ff)[:, cols], yf)
    p = lr.decision_function(sc.transform(Fe)[:, cols])
    res[f"linear_auc_{name}"] = float(roc_auc_score(ye, p))
    res[f"linear_sign_acc_{name}"] = float(np.mean((p > 0) == ye))
res["n_fit"], res["n_eval"] = int(len(yf)), int(len(ye))
print(json.dumps(res, indent=1))
json.dump(res, open(f"{OUT}/logs/probe_decoder3.json", "w"), indent=1)
