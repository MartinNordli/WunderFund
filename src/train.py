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


def loss_fn(pred, y, mask, kind):
    y = y.clamp(-CLIP, CLIP)
    err = (pred - y) ** 2
    if kind == "mse":
        w = mask[..., None].expand_as(err).float()
    elif kind == "wmse":  # weight by |clipped y|, mirrors the metric's weights
        w = mask[..., None].float() * y.abs()
    else:
        raise ValueError(kind)
    return (err * w).sum() / w.sum().clamp_min(1e-8)


def pooled_wpearson(pred, y, mask):
    """Differentiable |clip y|-weighted Pearson pooled over all masked rows of the whole batch
    (all sequences together, like the scorer), per target, averaged over targets.

    pred, y: (B, T, 2); mask: (B, T) bool. Computed in float64 for stable sums."""
    y = y.clamp(-CLIP, CLIP).double()
    p = pred.clamp(-CLIP, CLIP).double()  # scorer clips predictions too
    w = mask[..., None].double() * y.abs()
    sw = w.sum(dim=(0, 1)).clamp_min(1e-12)  # (2,)
    yc = y - (w * y).sum(dim=(0, 1)) / sw
    pc = p - (w * p).sum(dim=(0, 1)) / sw
    cov = (w * yc * pc).sum(dim=(0, 1))
    var = (w * yc * yc).sum(dim=(0, 1)) * (w * pc * pc).sum(dim=(0, 1))
    rho = cov / var.clamp_min(1e-12).sqrt()
    return rho.mean().float()


@torch.no_grad()
def predict(model, X, idx=None, batch_size=64, device="cuda"):
    """Full-sequence stateful prediction. Returns float32 (n, T, 2) in sorted(idx) order;
    warm-up rows set to 0."""
    model.eval()
    idx = np.arange(len(X)) if idx is None else np.sort(np.asarray(idx))
    out = np.zeros((len(idx), X.shape[1], 2), dtype=np.float32)
    loader = BatchLoader(X, None, idx, batch_size, shuffle=False)
    # Full fp32 for parity with the row-by-row ONNX CPU path (TF32 alone causes ~1e-3 drift).
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    pos = 0
    try:
        for xb, _, _ in loader:
            p, _ = model(torch.from_numpy(xb).to(device))
            out[pos:pos + len(xb)] = p.float().cpu().numpy()
            pos += len(xb)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    out[:, :WARMUP] = 0.0
    return out


def score_internal(model, X, y, idx, device):
    p = predict(model, X, idx, device=device)
    yy = np.asarray(y[np.sort(idx)])[:, WARMUP:]
    return float(np.mean([weighted_pearson_np(yy[..., k].ravel(), p[:, WARMUP:, k].ravel()) for k in range(2)]))


def fit(cfg, X, y, train_idx, val_idx=None, epochs=None, log=print, device="cuda"):
    """Train a model. If val_idx is given, keeps the best-val-epoch weights.

    Returns (model, history, best_epoch)."""
    set_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mod = models.get(cfg["model"])
    model = mod.build(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    epochs = epochs or cfg["epochs"]
    loader = BatchLoader(X, y, train_idx, cfg["batch_size"], shuffle=True, seed=cfg["seed"],
                         window=cfg.get("window"), thin_q=cfg.get("thin_q"))
    total = epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total,
                                                pct_start=cfg.get("warmup_frac", 0.05))
    best, best_state, best_epoch, hist = -1e9, None, epochs, []
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        tot_rho, n_rho = 0.0, 0
        for item in loader:
            xb, yb, start = item[:3]
            xb = torch.from_numpy(xb).to(device, non_blocking=True)
            yb = torch.from_numpy(yb).to(device, non_blocking=True)
            steps = torch.arange(start, start + xb.shape[1], device=device)
            mask = (steps >= WARMUP)
            if cfg.get("window"):
                mask = mask & (torch.arange(xb.shape[1], device=device) >= cfg.get("burn_in", WARMUP))
            mask = mask[None].expand(xb.shape[0], -1)
            if len(item) > 3:  # thinned batch: drop right padding (warm-up rows are kept, so index >= 99 is required)
                mask = mask & torch.from_numpy(item[3]).to(device, non_blocking=True)
            pred, _ = model(xb)
            loss = loss_fn(pred, yb, mask, cfg.get("loss", "mse"))
            lam = cfg.get("pearson_lambda", 0.0)
            if lam and xb.shape[0] >= cfg.get("pearson_min_seqs", 16):  # pooled rho needs many seqs
                rho = pooled_wpearson(pred, yb, mask)
                loss = loss + lam * (1.0 - rho)
                tot_rho, n_rho = tot_rho + rho.item(), n_rho + 1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            opt.step()
            sched.step()
            tot += loss.item()
            n += 1
        rec = {"epoch": ep, "loss": tot / max(n, 1), "sec": time.time() - t0}
        if n_rho:
            rec["train_batch_rho"] = tot_rho / n_rho
        if val_idx is not None and len(val_idx):
            rec["val_wp"] = score_internal(model, X, y, val_idx, device)
            if rec["val_wp"] > best:
                best, best_epoch = rec["val_wp"], ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        hist.append(rec)
        log(rec)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist, best_epoch
