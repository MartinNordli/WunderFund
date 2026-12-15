"""d-7 post-hoc diagnostic on internal val (256 fold-0 train seqs; held out from teacher 0, chain-disjoint),
train labels only, rows 99..19799. Does the causal parent predict the label component the teacher misses?
  wp(a, b) = all-rows |a|-weighted Pearson (a plays the target role).
Writes stage0/why_diag.json."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/cluster/home/martnal/WunderFund/wt/cons-d7-1")
from src import models  # noqa: E402
from src.data import load_split  # noqa: E402
from src.distill import readout, teacher_cfg  # noqa: E402
from src.main import split_indices  # noqa: E402
from src.train import predict  # noqa: E402

run = Path("/cluster/home/martnal/WunderFund/runs/cons-d7-1")
cfg = json.loads((run / "config.json").read_text())
tr = load_split("train")
_, val = split_indices(cfg, tr["folds"])
val = np.sort(val)
h = cfg["distill"]["delay"]
r0, r1 = 99, 20000 - h


def load(c, path):
    m = models.get(c["model"]).build(c)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.cuda()


tc = teacher_cfg(cfg)
T = readout(predict(load(tc, run / "ckpt" / "teacher0.pt"), tr["X"], val), h)[:, r0:r1]
S = predict(load(cfg, run / "ckpt" / "model.pt"), tr["X"], val)[:, r0:r1]
P = np.load(run / "stage0" / "parent_val.npy")[:, r0:r1]
y = np.clip(np.asarray(tr["y"][val])[:, r0:r1], -2, 2)


def wpearson(w, a, b):
    a = a - (w * a).sum() / w.sum()
    b = b - (w * b).sum() / w.sum()
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))


out = {}
for k in range(2):
    yy, tt, ss, pp, dd = y[..., k], np.clip(T[..., k], -2, 2), S[..., k], P[..., k], T[..., 2 + k]
    f = np.isfinite(yy) & np.isfinite(tt)
    yy, tt, ss, pp, dd = yy[f], tt[f], ss[f], pp[f], dd[f]
    w = np.abs(yy)
    res = yy - tt
    out[f"t{k}"] = {
        "wp_y_student": wpearson(w, yy, ss), "wp_y_parent": wpearson(w, yy, pp), "wp_y_teacher": wpearson(w, yy, tt),
        # how well each causal model tracks the teacher target (student's training target), weight |y|
        "wp_T_student": wpearson(w, tt, ss), "wp_T_parent": wpearson(w, tt, pp),
        # same under the student's own weights D^
        "wpD_T_student": wpearson(np.maximum(dd, 0), tt, ss), "wpD_T_parent": wpearson(np.maximum(dd, 0), tt, pp),
        # does a causal model predict what the teacher misses? (teacher bias in the causal component)
        "wp_resid_parent": wpearson(w, res, pp), "wp_resid_student": wpearson(w, res, ss),
        "std_student": float(ss.std()), "std_parent": float(pp.std()),
        "wp_student_parent": wpearson(w, pp, ss),
    }
(run / "stage0" / "why_diag.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
