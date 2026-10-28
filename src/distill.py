"""Knowledge distillation of a seed ensemble into one student (idea distill-ens3).

Config:
  "distill": {"teacher": "runs/<id>/teacher_train.npy", "alpha": 0.5,
              "teacher_runs": ["xo-gm1-sig4-1", "rev-xo-s0", "rev-xo-s1"]}

Stage `teacher` (src.main): loads each teacher run's ckpt/model.pt + config.json, predicts every TRAIN
sequence with the same causal batched path as the predict stage, and stores the float32 mean of the
teachers as float16 (n_train, 20000, 2) in train_ids order. The teachers saw these sequences in training,
so the soft targets are in-sample (accepted caveat). Before predicting train, each loaded teacher is
checked against its own stored preds/search.npy.

Training: the loader reads a TargetView that stacks [true y (2) | teacher (2)] on the last axis; loss_fn
then uses y_tgt = (1 - alpha) * clip(y) + alpha * clip(teacher) as the regression target, and keeps the
wmse weights |clip(y)| from the TRUE labels. Internal validation still scores against the true labels.
"""
import json
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _repo_path(p):
    p = Path(p)
    if p.is_absolute():
        return p
    import os
    return Path(os.environ.get("WF_REPO", REPO)) / p


class TargetView:
    """Read-only view: view[idx, sl] -> float32 (..., 4) = [y | teacher]. Supports the BatchLoader indexing."""

    def __init__(self, y, teacher):
        assert teacher.shape == y.shape, (teacher.shape, y.shape)
        self.y, self.t = y, teacher
        self.shape = (*y.shape[:-1], 4)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        a = np.asarray(self.y[key], dtype=np.float32)
        b = np.asarray(self.t[key], dtype=np.float32)
        return np.concatenate([a, b], -1)


def target_view(cfg, y):
    d = cfg["distill"]
    t = np.load(_repo_path(d["teacher"]), mmap_mode="r")
    return TargetView(y, t)


def build_teacher(cfg, run_dir, log, chunk=512):
    import torch
    from . import models
    from .data import load_split
    from .train import predict

    d = cfg["distill"]
    runs_root = _repo_path("runs")
    teachers = []
    for rid in d["teacher_runs"]:
        tcfg = json.loads((runs_root / rid / "config.json").read_text())
        m = models.get(tcfg["model"]).build(tcfg)
        m.load_state_dict(torch.load(runs_root / rid / "ckpt" / "model.pt", map_location="cpu"))
        m = m.cuda().eval()
        # sanity: reproduce the teacher's own stored search predictions
        s = load_split("search")["X"]
        ref = np.load(runs_root / rid / "preds" / "search.npy", mmap_mode="r")
        sub = np.arange(0, len(s), max(1, len(s) // 64))
        p = predict(m, s, sub)
        diff = float(np.abs(p - np.asarray(ref[sub])).max())
        log({"teacher": rid, "seed": tcfg["seed"], "search_check_max_abs_diff": diff})
        if diff > 2e-3:
            raise RuntimeError(f"teacher {rid} does not reproduce its search preds (diff {diff})")
        teachers.append(m)

    tr = load_split("train")
    X = tr["X"]
    out_path = _repo_path(d["teacher"])
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(len(X), X.shape[1], 2))
    t0 = time.time()
    for i in range(0, len(X), chunk):
        idx = np.arange(i, min(i + chunk, len(X)))
        acc = np.zeros((len(idx), X.shape[1], 2), dtype=np.float32)
        for m in teachers:
            acc += predict(m, X, idx)
        acc /= np.float32(len(teachers))
        out[idx[0]:idx[-1] + 1] = acc.astype(np.float16)
        log(f"teacher chunk {i}-{idx[-1]} done ({time.time() - t0:.0f}s)")
    out.flush()
    # teacher quality on the internal val seqs (held out from every teacher) vs. on 256 in-sample seqs
    from .data import WARMUP
    from .train import weighted_pearson_np
    folds = tr["folds"]
    val = np.arange(len(folds))[folds == 0][: cfg.get("val_seqs", 256)]
    ins = np.setdiff1d(np.arange(len(folds)), val)[:256]
    for name, idx in (("val", val), ("in_sample", ins)):
        yy = np.asarray(tr["y"][idx])[:, WARMUP:]
        pp = np.asarray(out[idx], dtype=np.float32)[:, WARMUP:]
        fin = np.isfinite(yy)
        wp = float(np.mean([weighted_pearson_np(yy[..., k][fin[..., k]], pp[..., k][fin[..., k]])
                            for k in range(2)]))
        log({"teacher_wp": name, "n": int(len(idx)), "wp": wp})
    log({"teacher_written": str(out_path), "shape": list(out.shape), "sec": time.time() - t0})
    return out_path
