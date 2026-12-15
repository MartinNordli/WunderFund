"""d-7 cross-fitted target diagnostics on train labels only (student training seqs, rows 99..19799).
Writes stage0/targets_diag.json. Run via bin/launch ... python <this file>."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/cluster/home/martnal/WunderFund/wt/cons-d7-1")
from src.data import load_split  # noqa: E402
from src.main import split_indices  # noqa: E402
from src.train import weighted_pearson_np  # noqa: E402

run = Path("/cluster/home/martnal/WunderFund/runs/cons-d7-1")
cfg = json.loads((run / "config.json").read_text())
tr = load_split("train")
tgt = np.load(cfg["distill"]["targets"], mmap_mode="r")
tr_idx, val = split_indices(cfg, tr["folds"])
rng = np.random.default_rng(0)
s = np.sort(rng.choice(tr_idx, 400, replace=False))
y = np.clip(np.asarray(tr["y"][s]), -2, 2)
t = np.asarray(tgt[s])
r0, r1 = 99, 20000 - cfg["distill"]["delay"]
out = {"n_seqs_sampled": int(len(s))}
for k in range(2):
    yy, T, D = y[:, r0:r1, k], t[:, r0:r1, k], t[:, r0:r1, 2 + k]
    f = np.isfinite(yy) & np.isfinite(T) & np.isfinite(D)
    yy, T, D = yy[f], T[f], D[f]
    w = np.abs(yy)
    out[f"t{k}"] = {
        "wp_T_vs_y": weighted_pearson_np(yy, T),
        "w_resid_var_y_minus_T_over_w_var_y": float((w * (yy - T) ** 2).sum() / (w * (yy - (w * yy).sum() / w.sum()) ** 2).sum()),
        "corr_D_absy": float(np.corrcoef(D, w)[0, 1]),
        "mean_D": float(D.mean()), "mean_absy": float(w.mean()),
        "std_T": float(T.std()), "std_y": float(yy.std()),
        "frac_D_below_0.05": float((D < 0.05).mean()),
        "tail_rows_raw": bool(np.allclose(t[:, r1:, k], y[:, r1:, k], equal_nan=True)),
    }
(run / "stage0" / "targets_diag.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
