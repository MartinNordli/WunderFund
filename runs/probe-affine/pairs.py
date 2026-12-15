"""c-4 zero-GPU probe: prediction averages on the 256 internal-val seqs (train labels), all-rows and soft-masked
(weights |y| * g_A, I-15). Heterogeneous pair (innovation + raw wmse) vs same-type seed pair."""
import sys
import numpy as np
REPO = "/cluster/home/martnal/WunderFund"
sys.path.insert(0, REPO + "/eval")
from run_eval import WARMUP
MODELS = ["baseline-gru-v2-s0", "baseline-gru-v2-s1", "baseline-gru-v2-s2", "rev-gm1-s0", "rev-gm1-s1", "cons-gm1-1",
          "rev-xo-s0", "rev-xo-s1", "xo-gm1-sig4-1", "cons-sig4-1", "cons-ep6-1", "cons-ep6-2"]
folds = np.load(REPO + "/data/dev/train_folds.npy")
val = np.where(folds == 0)[0][:256]
Y = np.clip(np.asarray(np.load(REPO + "/data/dev/train_y.npy", mmap_mode="r")[val])[:, WARMUP:].astype(np.float64), -2, 2)
L = Y.shape[1]
G = np.load(REPO + "/runs/anomaly/mask_g_trainval.npy").reshape(256, L, 2)[..., 0].astype(np.float64)
P12 = np.load(REPO + "/runs/anomaly/val_preds_12.npy", mmap_mode="r")
cache = {}
def pred(m):
    if m not in cache:
        cache[m] = np.clip(np.asarray(P12[MODELS.index(m)])[:, WARMUP:].astype(np.float64), -2, 2)
    return cache[m]
def wp(p, extra):
    out = []
    for t in range(2):
        y, q = Y[..., t], p[..., t]; w = np.abs(y) * extra
        sw = w.sum(); my = (w * y).sum() / sw; mq = (w * q).sum() / sw
        out.append((w * (y - my) * (q - mq)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (q - mq) ** 2).sum()))
    return np.mean(out)
COMBOS = {"xo (s2)": ["xo-gm1-sig4-1"], "xo + rev-xo-s1 (same type)": ["xo-gm1-sig4-1", "rev-xo-s1"],
          "xo + rev-xo-s0 (same type)": ["xo-gm1-sig4-1", "rev-xo-s0"],
          "xo + cons-gm1-1 (hetero, s2)": ["xo-gm1-sig4-1", "cons-gm1-1"],
          "xo + rev-gm1-s1 (hetero, s1)": ["xo-gm1-sig4-1", "rev-gm1-s1"],
          "3 xo seeds": ["xo-gm1-sig4-1", "rev-xo-s0", "rev-xo-s1"],
          "2 xo + 1 raw": ["xo-gm1-sig4-1", "rev-xo-s1", "rev-gm1-s0"]}
one = np.ones_like(G)
base = None
for name, ms in COMBOS.items():
    p = np.mean([pred(m) for m in ms], 0)
    a, s = wp(p, one), wp(p, G)
    if base is None:
        base = (a, s)
    print(f"{name:32s} all {a:.5f} ({a - base[0]:+.5f})  soft-masked {s:.5f} ({s - base[1]:+.5f})", flush=True)
