"""d-7: Rao-Blackwellised training targets from a cross-fitted hindsight teacher (training only).

  python -m src.distill teacher --half {0|1} --config runs/<id>/config.json

Teacher 0's per-epoch gate numbers (teacher read-out vs the causal parent on the internal-val rows, which no
teacher-0 training sequence shares a chain with) go to <run_dir>/stage0/teacher0_meta.json.

A teacher is the student's gru_innov architecture with 4 outputs, trained on labels delayed by
h = cfg.distill.delay rows (loss "teacher": wmse T head on y[s-h] + MSE D head on |clip y[s-h]|), so
its output at row r+h estimates E_w[y_r | x_{<=r+h}] and E[|y_r| | x_{<=r+h}]. Teacher `half` k is
trained on the train sequences whose fold is in cfg.distill.train_folds[k] (internal val excluded) and
predicts every other train sequence, so no teacher predicts its own training rows (L-15).

Targets file cfg.distill.targets: float32 (n_train, 20000, 4) = [T0, T1, D0, D1] in train order.
It starts as the raw recipe (T = clip y, D = |clip y|, NaN where y is NaN); each teacher overwrites
rows 99..19999-h of the sequences it predicts. Rows > 19999-h keep the raw label and weight.
The student (src.main fit with cfg.distill) trains with loss "soft" on this file.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import models
from .data import WARMUP, load_split
from .main import config_hash, logger, split_indices
from .train import CLIP, fit, predict, weighted_pearson_np


def teacher_cfg(cfg):
    d = cfg["distill"]
    t = {k: v for k, v in cfg.items() if k != "distill"}
    return {**t, "n_out": 4, "loss": "teacher", "delay": d["delay"], "level_lambda": d.get("teacher_level_lambda", cfg.get("level_lambda", 0.0))}


def halves(cfg, folds):
    """(train_idx, heldout_idx) for teacher half k; internal val never in a teacher's training set."""
    _, val = split_indices({k: v for k, v in cfg.items() if k != "max_train_seqs"}, folds)
    out = []
    for tf in cfg["distill"]["train_folds"]:
        intr = np.isin(folds, tf)
        tr = np.setdiff1d(np.where(intr)[0], val)
        out.append((tr, np.where(~intr)[0]))
    return out, val


def train_chains():
    """split_v2 chain id of every train sequence (train_ids order), or None if the split file is absent."""
    f = Path(os.environ.get("WF_REPO", Path(__file__).resolve().parents[1])) / "data" / "splits" / "split_v2.json"
    if not f.exists():
        return None
    return np.asarray(json.loads(f.read_text())["train_chain"])


def readout(p, h):
    """Teacher preds (n, T, 4) at row s estimate row s-h: return (n, T, 4) aligned to the labelled row,
    NaN where no read-out exists (r < WARMUP or r > T-1-h)."""
    a = np.full_like(p, np.nan)
    a[:, WARMUP:p.shape[1] - h] = p[:, WARMUP + h:]
    return a


def wp_rows(y, p, r0, r1):
    """Mean over targets of the all-rows weighted Pearson on rows [r0, r1)."""
    y, p = y[:, r0:r1], p[:, r0:r1]
    fin = np.isfinite(y) & np.isfinite(p)
    return float(np.mean([weighted_pearson_np(y[..., k][fin[..., k]], p[..., k][fin[..., k]]) for k in range(2)]))


def gate_numbers(cfg, tp_val, y_val, parent_val):
    """Teacher (aligned read-out) vs causal parent on the internal-val rows [99, 20000-h)."""
    h = cfg["distill"]["delay"]
    r1 = y_val.shape[1] - h
    T, D = tp_val[..., :2], tp_val[..., 2:]
    yc = np.clip(y_val, -CLIP, CLIP)
    out = {"teacher_wp": wp_rows(y_val, T, WARMUP, r1)}
    if parent_val is not None:
        out["parent_wp"] = wp_rows(y_val, parent_val, WARMUP, r1)
        out["gain"] = out["teacher_wp"] - out["parent_wp"]
    a, d = np.abs(yc[:, WARMUP:r1]).ravel(), D[:, WARMUP:r1].ravel()
    f = np.isfinite(a) & np.isfinite(d)
    out["D_corr_absy"] = float(np.corrcoef(a[f], d[f])[0, 1])
    # target noise: w-weighted MSE of the label against the teacher's T vs against the parent
    w = np.abs(yc[:, WARMUP:r1])
    for name, q in (("teacher", T), ("parent", parent_val)):
        if q is None:
            continue
        e = (yc[:, WARMUP:r1] - np.clip(q[:, WARMUP:r1], -CLIP, CLIP)) ** 2
        f = np.isfinite(e) & np.isfinite(w)
        out[f"wmse_{name}"] = float((e[f] * w[f]).sum() / w[f].sum())
    return out


def parent_val_preds(cfg, X, val, run_dir):
    pd_ = cfg["distill"].get("parent_run")
    if not pd_:
        return None
    pdir = Path(pd_)
    pc = json.loads((pdir / "config.json").read_text())
    cache = run_dir / "stage0" / "parent_val.npy"
    if cache.exists():
        return np.load(cache)
    m = models.get(pc["model"]).build(pc)
    m.load_state_dict(torch.load(pdir / "ckpt" / "model.pt", map_location="cpu"))
    p = predict(m.cuda(), X, val)
    np.save(cache, p)
    return p


def init_targets(path, y, chunk=256):
    n, T, _ = y.shape
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n, T, 4))
    for i in range(0, n, chunk):
        yc = np.clip(np.asarray(y[i:i + chunk], dtype=np.float32), -CLIP, CLIP)
        out[i:i + chunk, :, :2] = yc
        out[i:i + chunk, :, 2:] = np.abs(yc)
    out.flush()
    return out


def stage_teacher(cfg, run_dir, half, log):
    tr = load_split("train")
    X, y, folds = tr["X"], tr["y"], tr["folds"]
    tc = {**teacher_cfg(cfg), "seed": cfg["seed"] + 100 * (half + 1)}
    h = tc["delay"]
    hs, val = halves(cfg, folds)
    tr_idx, ho_idx = hs[half]
    if cfg.get("max_train_seqs"):  # probe only: subsample the teacher's training and held-out sets
        rng = np.random.default_rng(cfg["seed"])
        tr_idx = np.sort(rng.choice(tr_idx, cfg["max_train_seqs"], replace=False))
        ho_idx = np.sort(rng.choice(ho_idx, cfg["max_train_seqs"], replace=False))
    assert not np.isin(val, tr_idx).any()
    assert not np.isin(ho_idx, tr_idx).any()
    chains = train_chains()
    if chains is not None:  # halves must share no chain (L-15: no teacher predicts its own neighbourhood)
        assert not np.isin(chains[ho_idx], chains[tr_idx]).any(), "teacher halves share a chain"
        if np.isin(val, ho_idx).all():  # the gate half: internal val is a clean held-out set
            assert not np.isin(chains[val], chains[tr_idx]).any(), "internal val shares a chain with the teacher"
    log({"teacher_half": half, "train_folds": cfg["distill"]["train_folds"][half], "n_train": int(len(tr_idx)),
         "n_heldout": int(len(ho_idx)), "delay": h, "val_heldout": bool(np.isin(val, ho_idx).all()), "teacher_cfg_hash": config_hash(tc)})
    (run_dir / "stage0").mkdir(exist_ok=True)
    (run_dir / "ckpt").mkdir(exist_ok=True)
    y_val = np.asarray(y[np.sort(val)])
    parent_val = parent_val_preds(cfg, X, val, run_dir)

    def cb(model):
        tp = readout(predict(model, X, val), h)
        g = gate_numbers(cfg, tp, y_val, parent_val)
        return {f"gate_{k}": v for k, v in g.items()}

    t0 = time.time()
    model, hist, _ = fit(tc, X, y, tr_idx, None, log=log, epoch_cb=cb)
    fit_s = time.time() - t0
    torch.save(model.state_dict(), run_dir / "ckpt" / f"teacher{half}.pt")
    gate = {k[5:]: v for k, v in hist[-1].items() if k.startswith("gate_")}

    tpath = Path(cfg["distill"]["targets"])
    tpath.parent.mkdir(parents=True, exist_ok=True)
    tgt = (np.load(tpath, mmap_mode="r+") if tpath.exists() else init_targets(tpath, y))
    done_p = tpath.with_suffix(".done.json")
    done = json.loads(done_p.read_text()) if done_p.exists() else {}
    t1 = time.time()
    ho = np.sort(ho_idx)
    for i in range(0, len(ho), 512):
        b = ho[i:i + 512]
        a = readout(predict(model, X, b), h)  # (nb, T, 4) aligned, NaN outside [99, T-h)
        cur = np.asarray(tgt[b])
        yb = np.asarray(y[b])
        ok = np.isfinite(a[..., :2]) & np.isfinite(yb)  # replace only rows with a read-out and a label
        cur[..., :2] = np.where(ok, np.clip(a[..., :2], -CLIP, CLIP), cur[..., :2])
        cur[..., 2:] = np.where(ok, np.maximum(a[..., 2:], 0.0), cur[..., 2:])
        tgt[b] = cur
    tgt.flush()
    # held-out teacher quality over all predicted sequences (labels of train only)
    done[str(half)] = {"n_heldout": int(len(ho)), "gate_internal_val": gate, "fit_s": fit_s,
                       "predict_write_s": time.time() - t1, "history": hist,
                       "teacher_cfg_hash": config_hash(tc)}
    done_p.write_text(json.dumps(done, indent=1))
    (run_dir / "stage0" / f"teacher{half}_meta.json").write_text(json.dumps(done[str(half)], indent=1))
    log({"teacher_half_done": half, "gate": gate, "fit_s": fit_s})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["teacher"])
    ap.add_argument("--half", type=int, default=0)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    run_dir = Path(a.config).parent
    cfg = json.loads(Path(a.config).read_text())
    (run_dir / "logs").mkdir(exist_ok=True)
    log = logger(run_dir)
    stage_teacher(cfg, run_dir, a.half, log)


if __name__ == "__main__":
    main()
