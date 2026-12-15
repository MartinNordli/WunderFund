"""CPU probe for d-2 / gm-5 / brief D2: per-unit-group affine recalibration, cross-fitted on the 256
internal-val train sequences (train labels only). Models from runs/anomaly/val_preds_12.npy."""
import sys
import numpy as np
REPO = "/cluster/home/martnal/WunderFund"
sys.path.insert(0, REPO + "/eval")
import metric
from run_eval import seq_units, WARMUP
MODELS = ["baseline-gru-v2-s0", "baseline-gru-v2-s1", "baseline-gru-v2-s2", "rev-gm1-s0", "rev-gm1-s1", "cons-gm1-1",
          "rev-xo-s0", "rev-xo-s1", "xo-gm1-sig4-1", "cons-sig4-1", "cons-ep6-1", "cons-ep6-2"]
folds = np.load(REPO + "/data/dev/train_folds.npy")
val = np.where(folds == 0)[0][:256]
Y = np.asarray(np.load(REPO + "/data/dev/train_y.npy", mmap_mode="r")[val])[:, WARMUP:].astype(np.float64)
P12 = np.load(REPO + "/runs/anomaly/val_preds_12.npy", mmap_mode="r")
g = seq_units(np.load(REPO + "/data/dev/train_y.npy", mmap_mode="r")[val])
Yc = np.clip(Y, -2, 2)

def score(p):
    return np.mean([metric.weighted_pearson(Y[..., t].ravel(), p[..., t].ravel()) for t in range(2)])

rng = np.random.default_rng(0)
half = rng.permutation(256) < 128
for name in ("cons-ep6-1", "xo-gm1-sig4-1", "rev-xo-s0", "cons-gm1-1"):
    P = np.asarray(P12[MODELS.index(name)])[:, WARMUP:].astype(np.float64)
    Q = P.copy()
    for fit_mask in (half, ~half):
        app = ~fit_mask
        for k in range(4):
            for t in range(2):
                f = fit_mask & (g == k); a_ = app & (g == k)
                if f.sum() < 3 or a_.sum() == 0:
                    continue
                y, p = Yc[f, :, t].ravel(), np.clip(P[f, :, t].ravel(), -2, 2)
                w = np.abs(y)
                A = np.stack([p, np.ones_like(p)], 1)
                coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
                Q[a_, :, t] = coef[0] * P[a_, :, t] + coef[1]
    print(f"{name:15s} raw {score(P):.5f}  crossfit group-affine {score(Q):.5f}  delta {score(Q) - score(P):+.5f}",
          " group sizes", np.bincount(g, minlength=4), flush=True)
