"""fit / predict for sequence models on data/dev memmaps."""
import math
import time

import numpy as np
import torch

from . import models
from .data import WARMUP, BatchLoader

CLIP = 2.0


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def weighted_pearson_np(y, p):
    """Fast in-training monitor (same formula as eval/metric.py, not used for selection by the scorer)."""
    y = np.clip(y.astype(np.float64), -CLIP, CLIP)
    p = np.clip(p.astype(np.float64), -CLIP, CLIP)
    w = np.abs(y)
    if w.sum() < 1e-8:
        return 0.0
    yc, pc = y - (w * y).sum() / w.sum(), p - (w * p).sum() / w.sum()
    den = math.sqrt((w * yc * yc).sum() * (w * pc * pc).sum())
    return float((w * yc * pc).sum() / den) if den > 0 else 0.0


def loss_fn(pred, y, mask, kind, level_lambda=0.0, delay=0):
    """kind: mse | wmse on y (B,T,2); teacher (d-7): pred (B,T,4) = [T head (wmse) | D head (MSE on
    |clip y|)] on labels delayed by `delay` rows; soft (d-7 student): y (B,T,4) = [T target | D weight]."""
    if delay:  # target at row s is y[s - delay]; the first `delay` rows have none
        y = torch.cat([torch.full_like(y[:, :delay], float("nan")), y[:, :-delay]], 1)
    if kind == "soft":
        tgt, wd = y[..., :2], y[..., 2:]
        fin = torch.isfinite(tgt) & torch.isfinite(wd)
        y = torch.where(fin, tgt, torch.zeros_like(tgt)).clamp(-CLIP, CLIP)
        w = mask[..., None].float() * torch.where(fin, wd, torch.zeros_like(wd)).clamp_min(0)
        err = (pred - y) ** 2
    else:
        aux = pred[..., 2:] if kind == "teacher" else None
        pred = pred[..., :2]
        fin = torch.isfinite(y)  # rows without a target (NaN) carry zero weight
        y = torch.where(fin, y, torch.zeros_like(y)).clamp(-CLIP, CLIP)
        err = (pred - y) ** 2
        if kind == "mse":
            w = mask[..., None].expand_as(err).float()
        elif kind in ("wmse", "teacher"):  # weight by |clipped y|, mirrors the metric's weights
            w = mask[..., None].float() * y.abs()
        else:
            raise ValueError(kind)
    w = w * fin
    wsum = w.sum().clamp_min(1e-8)
    loss = (err * w).sum() / wsum
    if level_lambda:
        loss = loss + level_lambda * within_seq_loss(pred, y, w, wsum)
    if kind == "teacher":  # D head: unweighted MSE on |clip y| over the supervised rows
        m = mask[..., None].float() * fin
        loss = loss + (((aux - y.abs()) ** 2) * m).sum() / m.sum().clamp_min(1e-8)
    return loss


def within_seq_loss(pred, y, w, wsum):
    """Level-decoupled term (training only, d-3): weighted squared error after removing each
    sequence's w-weighted mean (over its supervised rows, per target) from both y and pred.
    pred, y, w: (B, T, 2); the means are taken over T for each (sequence, target)."""
    ws = w.sum(1, keepdim=True).clamp_min(1e-8)
    ybar = (w * y).sum(1, keepdim=True) / ws
    fbar = (w * pred).sum(1, keepdim=True) / ws
    dev = ((y - ybar) - (pred - fbar)) ** 2
    return (dev * w).sum() / wsum


@torch.no_grad()
def predict(model, X, idx=None, batch_size=64, device="cuda"):
    """Full-sequence stateful prediction. Returns float32 (n, T, 2) in sorted(idx) order;
    warm-up rows set to 0."""
    model.eval()
    idx = np.arange(len(X)) if idx is None else np.sort(np.asarray(idx))
    out = None
    loader = BatchLoader(X, None, idx, batch_size, shuffle=False)
    # Full fp32 for parity with the row-by-row ONNX CPU path (TF32 alone causes ~1e-3 drift).
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    pos = 0
    try:
        for xb, _, _ in loader:
            p, _ = model(torch.from_numpy(xb).to(device))
            if out is None:
                out = np.zeros((len(idx), X.shape[1], p.shape[-1]), dtype=np.float32)
            out[pos:pos + len(xb)] = p.float().cpu().numpy()
            pos += len(xb)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    out[:, :WARMUP] = 0.0
    return out


def score_internal(model, X, y, idx, device):
    p = predict(model, X, idx, device=device)
    yy = np.asarray(y[np.sort(idx)])[:, WARMUP:]
    pp = p[:, WARMUP:]
    fin = np.isfinite(yy)
    return float(np.mean([weighted_pearson_np(yy[..., k][fin[..., k]], pp[..., k][fin[..., k]]) for k in range(2)]))


def fit(cfg, X, y, train_idx, val_idx=None, epochs=None, log=print, device="cuda", y_fit=None, epoch_cb=None):
    """Train a model. If val_idx is given, keeps the best-val-epoch weights (scored on the raw y).
    y_fit: training targets if not y (d-7 soft targets). epoch_cb(model) -> dict, logged per epoch.

    Returns (model, history, best_epoch)."""
    set_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mod = models.get(cfg["model"])
    model = mod.build(cfg).to(device)
    if hasattr(model, "fit_constants"):  # causal input constants, fitted on the training sequences only
        k = model.fit_constants(X, train_idx)
        rec = {"n_seqs": k["n_seqs"], "n_pairs": k["n_pairs"]}
        if hasattr(X, "split_counts"):  # full-data view: how many sampled sequences per split
            rec["by_split"] = X.split_counts(k["idx"])
        log({"input_constants": rec})
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    epochs = epochs or cfg["epochs"]
    loader = BatchLoader(X, y if y_fit is None else y_fit, train_idx, cfg["batch_size"], shuffle=True, seed=cfg["seed"],
                         window=cfg.get("window"))
    total = epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total,
                                                pct_start=cfg.get("warmup_frac", 0.05))
    best, best_state, best_epoch, hist = -1e9, None, epochs, []
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for xb, yb, start in loader:
            xb = torch.from_numpy(xb).to(device, non_blocking=True)
            yb = torch.from_numpy(yb).to(device, non_blocking=True)
            steps = torch.arange(start, start + xb.shape[1], device=device)
            delay = cfg.get("delay", 0)
            mask = (steps >= WARMUP + delay)
            if cfg.get("window"):
                mask = mask & (torch.arange(xb.shape[1], device=device) >= cfg.get("burn_in", WARMUP))
            mask = mask[None].expand(xb.shape[0], -1)
            pred, _ = model(xb)
            loss = loss_fn(pred, yb, mask, cfg.get("loss", "mse"), cfg.get("level_lambda", 0.0), delay)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            opt.step()
            sched.step()
            tot += loss.item()
            n += 1
        rec = {"epoch": ep, "loss": tot / max(n, 1), "sec": time.time() - t0}
        if val_idx is not None and len(val_idx):
            rec["val_wp"] = score_internal(model, X, y, val_idx, device)
            if rec["val_wp"] > best:
                best, best_epoch = rec["val_wp"], ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch_cb is not None:
            rec.update(epoch_cb(model))
        hist.append(rec)
        log(rec)
    if cfg.get("final_ckpt"):  # L-17: keep the annealed final checkpoint (val still logged)
        best_state, best_epoch = None, epochs
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist, best_epoch
