"""Reviewer mechanism check on internal val (256 fold-0 train seqs, teacher 0 held out; train labels only).
Does the part of the student that differs from the parent track the teacher's error e = T^ - y?
  S_perp = S - b P (|y|-weighted regression of S on P). If corr_w(S_perp, e) >> 0 and corr_w(S_perp, y) <= 0,
  the student's extra variation is the teacher's (causally predictable) error, not signal.
Writes runs/cons-d7-1/review/mechanism_check.json."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/cluster/home/martnal/WunderFund/wt/cons-d7-1")
from src import models  # noqa: E402
from src.data import load_split  # noqa: E402
from src.main import split_indices  # noqa: E402
from src.train import predict  # noqa: E402

torch.set_num_threads(8)
run = Path("/cluster/home/martnal/WunderFund/runs/cons-d7-1")
cfg = json.loads((run / "config.json").read_text())
tr = load_split("train")
_, val = split_indices(cfg, tr["folds"])
v = np.sort(val)
m = models.get(cfg["model"]).build(cfg)
m.load_state_dict(torch.load(run / "ckpt" / "model.pt", map_location="cpu"))
S = predict(m, tr["X"], v, device="cpu")
P = np.load(run / "stage0" / "parent_val.npy")
tgt = np.load(cfg["distill"]["targets"], mmap_mode="r")
T = np.asarray(tgt[v])
y = np.clip(np.asarray(tr["y"][v], dtype=np.float32), -2, 2)


def wc(w, a, b):
    a = a - (w * a).sum() / w.sum()
    b = b - (w * b).sum() / w.sum()
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))


out = {}
for k in range(2):
    sl = (slice(None), slice(99, 19800), k)
    yy, tt, ss, pp = y[sl].ravel(), T[sl].ravel(), S[sl].ravel(), P[sl].ravel()
    f = np.isfinite(yy) & np.isfinite(tt)
    yy, tt, ss, pp = yy[f], tt[f], ss[f], pp[f]
    w = np.abs(yy)
    pc = pp - (w * pp).sum() / w.sum()
    sc = ss - (w * ss).sum() / w.sum()
    b = float((w * sc * pc).sum() / (w * pc * pc).sum())
    sp = sc - b * pc
    e = tt - yy
    out[f"t{k}"] = {"wp_y_S": wc(w, yy, ss), "wp_y_P": wc(w, yy, pp), "b_S_on_P": b,
                    "var_ratio_Sperp_over_S": float((w * sp * sp).sum() / (w * sc * sc).sum()),
                    "corr_Sperp_teacher_err": wc(w, sp, e), "corr_Sperp_y": wc(w, sp, yy),
                    "corr_Sperp_T": wc(w, sp, tt), "corr_P_teacher_err": wc(w, pc, e)}
(run / "review" / "mechanism_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
