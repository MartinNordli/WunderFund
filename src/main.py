"""Single candidate entrypoint (protocol section 4.4).

  python -m src.main <stage> --config runs/<id>/config.json
  stages: fit | predict | export | oof | all (fit+predict+export[+oof if cfg.oof]) | probe

Outputs (run dir = directory of the config):
  ckpt/model.pt, train_meta.json, preds/search.npy, preds/vault.npy, [preds/oof.npy],
  submission/{solution.py, model.onnx}
Prediction format: float32 (n_seq, 20000, 2) in data/dev/<split>_ids.npy order; warm-up rows 0.
OOF format: same, over the train split in train_ids.npy order, fold f predicted by a model
trained on folds != f (fixed epochs = best epoch of the main fit).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import models
from .data import full_train_view, load_split
from .export import export_submission
from .train import fit, predict


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def split_indices(cfg, folds):
    """Internal validation = first cfg.val_seqs train sequences of fold 0 (labels we may use)."""
    idx = np.arange(len(folds))
    val = idx[folds == 0][: cfg.get("val_seqs", 256)]
    tr = np.setdiff1d(idx, val)
    if cfg.get("max_train_seqs"):
        tr = np.random.default_rng(cfg["seed"]).choice(tr, cfg["max_train_seqs"], replace=False)
    return tr, val


def logger(run_dir):
    f = open(run_dir / "logs" / "train.log", "a")

    def log(x):
        line = json.dumps(x) if not isinstance(x, str) else x
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def full_indices(cfg, X, folds):
    """Full-data mode: train minus the internal val (unchanged) + every sequence of the extra splits,
    as global indices into the ConcatSeqs view. max_train_seqs (smoke tests) subsamples the union."""
    tr_idx, val_idx = split_indices({k: v for k, v in cfg.items() if k != "max_train_seqs"}, folds)
    tr_idx = np.concatenate([tr_idx, np.arange(X.offsets[1], len(X))])
    if cfg.get("max_train_seqs"):
        tr_idx = np.random.default_rng(cfg["seed"]).choice(tr_idx, cfg["max_train_seqs"], replace=False)
    return tr_idx, val_idx


def stage_fit(cfg, run_dir, log):
    tr = load_split("train")
    if cfg.get("full_labels") is not None:  # train + search/vault labels from $WF_LABELS (bin/train_full only)
        X, y = full_train_view(cfg["full_labels"])
        tr_idx, val_idx = full_indices(cfg, X, tr["folds"])
        by_split = X.split_counts(tr_idx)
        log({"full_labels": cfg["full_labels"], "train_seqs_by_split": by_split})
    else:
        X, y = tr["X"], tr["y"]
        tr_idx, val_idx = split_indices(cfg, tr["folds"])
        by_split = {"train": int(len(tr_idx))}
    seq_w = None
    if cfg.get("seq_weights"):  # gm-4: per-train-sequence loss weights (train_ids order, features only)
        if cfg.get("full_labels") is not None:
            raise RuntimeError("seq_weights are defined for the train split only")
        seq_w = np.load(cfg["seq_weights"]).astype(np.float32)
        assert seq_w.shape == (len(tr["folds"]),), seq_w.shape
        seq_w = seq_w / seq_w[tr_idx].mean()
        ww = seq_w[tr_idx].astype(np.float64)
        log({"seq_weights": cfg["seq_weights"], "mean": float(ww.mean()), "min": float(ww.min()),
             "max": float(ww.max()), "ess": float(ww.sum() ** 2 / (ww * ww).sum()), "n": int(len(ww))})
    t0 = time.time()
    model, hist, best_epoch = fit(cfg, X, y, tr_idx, val_idx, log=log, seq_w=seq_w)
    (run_dir / "ckpt").mkdir(exist_ok=True)
    torch.save(model.state_dict(), run_dir / "ckpt" / "model.pt")
    meta = {"config_hash": config_hash(cfg), "best_epoch": best_epoch, "history": hist,
            "train_seqs": int(len(tr_idx)), "train_seqs_by_split": by_split,
            "val_seqs": int(len(val_idx)), "fit_s": time.time() - t0,
            "family": model.family}
    (run_dir / "train_meta.json").write_text(json.dumps(meta, indent=1))
    return model


def load_model(cfg, run_dir, device="cuda"):
    model = models.get(cfg["model"]).build(cfg)
    model.load_state_dict(torch.load(run_dir / "ckpt" / "model.pt", map_location="cpu"))
    return model.to(device)


def stage_predict(cfg, run_dir, log, model=None):
    model = model or load_model(cfg, run_dir)
    (run_dir / "preds").mkdir(exist_ok=True)
    for split in ("search", "vault"):
        t0 = time.time()
        p = predict(model.cuda(), load_split(split)["X"])
        np.save(run_dir / "preds" / f"{split}.npy", p)
        log(f"predicted {split} {p.shape} in {time.time() - t0:.0f}s")


def stage_oof(cfg, run_dir, log):
    if cfg.get("full_labels") is not None:
        raise RuntimeError("oof is undefined for a full_labels run (its folds would leak search/vault)")
    tr = load_split("train")
    meta = json.loads((run_dir / "train_meta.json").read_text())
    oof = np.lib.format.open_memmap(run_dir / "preds" / "oof.npy", mode="w+", dtype=np.float32,
                                    shape=(len(tr["ids"]), tr["X"].shape[1], 2))
    for f in range(int(tr["folds"].max()) + 1):
        hold = np.where(tr["folds"] == f)[0]
        rest = np.where(tr["folds"] != f)[0]
        m, _, _ = fit({**cfg, "seed": cfg["seed"] + 1000 + f}, tr["X"], tr["y"], rest, None,
                      epochs=meta["best_epoch"], log=log)
        oof[hold] = predict(m, tr["X"], hold)
        log(f"oof fold {f} done")
    oof.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "predict", "export", "oof", "all", "probe"])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg_path = Path(a.config)
    run_dir = cfg_path.parent
    cfg = json.loads(cfg_path.read_text())
    (run_dir / "logs").mkdir(exist_ok=True)
    log = logger(run_dir)
    log(f"stage={a.stage} config_hash={config_hash(cfg)}")

    if a.stage == "probe":  # quick end-to-end smoke test, no outputs written
        cfg = {**cfg, "epochs": 1, "max_train_seqs": cfg.get("probe_seqs", 64), "val_seqs": 32}
        tr = load_split("train")
        tr_idx, val_idx = split_indices(cfg, tr["folds"])
        sw = np.load(cfg["seq_weights"]).astype(np.float32) if cfg.get("seq_weights") else None
        t0 = time.time()
        fit(cfg, tr["X"], tr["y"], tr_idx, val_idx, log=log, seq_w=sw)
        log(f"probe ok in {time.time() - t0:.0f}s")
        return
    model = None
    if a.stage in ("fit", "all"):
        model = stage_fit(cfg, run_dir, log)
    if a.stage in ("predict", "all"):
        stage_predict(cfg, run_dir, log, model)
    if a.stage in ("export", "all"):
        export_submission(model or load_model(cfg, run_dir, "cpu"), cfg, run_dir / "submission")
        log("exported submission/")
    if a.stage == "oof" or (a.stage == "all" and cfg.get("oof")):
        stage_oof(cfg, run_dir, log)


if __name__ == "__main__":
    main()
