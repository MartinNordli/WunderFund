"""Reviewer spot-check of the d-7 targets file (train labels only; no search/vault labels).
1. shape/order: targets.npy matches train_y; WP(y_i[r], T_j[r+k]) peaks at k=0 and j=i (no row shift, no seq mix-up)
2. raw rows: r<99 and r>=19800 keep clip(y) / |clip(y)|; fraction of rows 99..19799 actually replaced
3. per teacher half quality (teacher-0 held-out = folds 0,3,4; teacher-1 held-out = folds 1,2)
4. causal attenuation on internal val (teacher-0 held out): slope of y and of T^ on the causal parent pred
Writes runs/cons-d7-1/review/align_check.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/cluster/home/martnal/WunderFund/wt/cons-d7-1")
from src.data import load_split  # noqa: E402
from src.main import split_indices  # noqa: E402

run = Path("/cluster/home/martnal/WunderFund/runs/cons-d7-1")
cfg = json.loads((run / "config.json").read_text())
h = cfg["distill"]["delay"]
tr = load_split("train")
Y, F = tr["y"], np.asarray(tr["folds"])
tgt = np.load(cfg["distill"]["targets"], mmap_mode="r")
tr_idx, val = split_indices(cfg, F)
out = {"targets_shape": list(tgt.shape), "y_shape": list(Y.shape), "n_student_train": int(len(tr_idx)),
       "val_in_student_train": bool(np.isin(val, tr_idx).any()), "fold_values": sorted(set(F.tolist()))}


def wp(y, p):
    f = np.isfinite(y) & np.isfinite(p)
    y, p = y[f], p[f]
    w = np.abs(y)
    yc = y - (w * y).sum() / w.sum()
    pc = p - (w * p).sum() / w.sum()
    return float((w * yc * pc).sum() / np.sqrt((w * yc * yc).sum() * (w * pc * pc).sum()))


rng = np.random.default_rng(123)
r0, r1 = 99 + h, 19800 - h  # interior rows so every shift in +-h stays inside [99, 19800)
shifts = [-200, -50, -10, -1, 0, 1, 10, 50, 200]
halves = {"teacher0_heldout": np.setdiff1d(np.where(np.isin(F, [0, 3, 4]))[0], val),
          "teacher1_heldout": np.where(np.isin(F, [1, 2]))[0]}
for name, pool in halves.items():
    s = np.sort(rng.choice(pool, 24, replace=False))
    y = np.clip(np.asarray(Y[s], dtype=np.float32), -2, 2)
    t = np.asarray(tgt[s])
    res = {"seqs": s.tolist()}
    for k in range(2):
        res[f"t{k}_wp_by_shift"] = {str(d): wp(y[:, r0:r1, k], t[:, r0 + d:r1 + d, k]) for d in shifts}
        res[f"t{k}_wp_seq_rolled"] = wp(y[:, r0:r1, k], np.roll(t, 1, axis=0)[:, r0:r1, k])
        res[f"t{k}_wp_full_99_19800"] = wp(y[:, 99:19800, k], t[:, 99:19800, k])
    yc = y
    fin = np.isfinite(yc)
    head_ok = np.allclose(t[:, :99, :2], yc[:, :99], equal_nan=True) and np.allclose(t[:, :99, 2:], np.abs(yc[:, :99]), equal_nan=True)
    tail_ok = np.allclose(t[:, 19800:, :2], yc[:, 19800:], equal_nan=True) and np.allclose(t[:, 19800:, 2:], np.abs(yc[:, 19800:]), equal_nan=True)
    mid = (t[:, 99:19800, :2] != yc[:, 99:19800]) & fin[:, 99:19800]
    res.update({"head_rows_raw": bool(head_ok), "tail_rows_raw": bool(tail_ok),
                "frac_mid_rows_replaced": float(mid.sum() / fin[:, 99:19800].sum()),
                "nan_T_where_y_finite": int((np.isnan(t[..., :2]) & fin).sum()),
                "D_min": float(np.nanmin(t[:, 99:19800, 2:])), "D_mean": float(np.nanmean(t[:, 99:19800, 2:]))})
    out[name] = res

# 4. causal attenuation on internal val: parent_val.npy rows = sorted(val); targets for val come from teacher 0
v = np.sort(val)
P = np.load(run / "stage0" / "parent_val.npy")
y = np.clip(np.asarray(Y[v], dtype=np.float32), -2, 2)
t = np.asarray(tgt[v])
att = {}
for k in range(2):
    yy, tt, dd, pp = y[:, 99:19800, k].ravel(), t[:, 99:19800, k].ravel(), t[:, 99:19800, 2 + k].ravel(), P[:, 99:19800, k].ravel()
    f = np.isfinite(yy) & np.isfinite(tt) & np.isfinite(pp)
    yy, tt, dd, pp = yy[f], tt[f], dd[f], pp[f]
    a = {}
    for wname, w in (("absy", np.abs(yy)), ("D", np.maximum(dd, 0))):
        def cov(a_, b_):
            return float((w * (a_ - (w * a_).sum() / w.sum()) * (b_ - (w * b_).sum() / w.sum())).sum() / w.sum())
        a[wname] = {"slope_y_on_parent": cov(yy, pp) / cov(pp, pp), "slope_T_on_parent": cov(tt, pp) / cov(pp, pp),
                    "slope_resid_on_parent": cov(yy - tt, pp) / cov(pp, pp)}
        a[wname]["T_keeps_frac_of_causal_slope"] = a[wname]["slope_T_on_parent"] / a[wname]["slope_y_on_parent"]
    a["wp_y_T"] = wp(yy, tt)
    att[f"t{k}"] = a
out["val_causal_attenuation"] = att
(run / "review" / "align_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
