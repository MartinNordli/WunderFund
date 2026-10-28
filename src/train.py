"""fit / predict for sequence models on data/dev memmaps."""
import math
import time

import numpy as np
import torch

from . import models
from .data import WARMUP, BatchLoader
from .models.jlat import UNITS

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
    fin = torch.isfinite(y)  # rows without a target (NaN) carry zero weight
    y = torch.where(fin, y, torch.zeros_like(y)).clamp(-CLIP, CLIP)
    err = (pred - y) ** 2
    if kind == "mse":
        w = mask[..., None].expand_as(err).float()
    elif kind == "wmse":  # weight by |clipped y|, mirrors the metric's weights
        w = mask[..., None].float() * y.abs()
    else:
        raise ValueError(kind)
    w = w * fin
    return (err * w).sum() / w.sum().clamp_min(1e-8)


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


def _wp2(yy, pp):
    fin = np.isfinite(yy)
    return float(np.mean([weighted_pearson_np(yy[..., k][fin[..., k]], pp[..., k][fin[..., k]]) for k in range(2)]))


def score_internal(model, X, y, idx, device, groups=None):
    """Mean WP over t0/t1 on rows >= WARMUP. With groups (per sorted idx), also returns WP per group."""
    p = predict(model, X, idx, device=device)
    yy = np.asarray(y[np.sort(idx)])[:, WARMUP:]
    pp = p[:, WARMUP:]
    wp = _wp2(yy, pp)
    if groups is None:
        return wp
    return wp, {int(g): _wp2(yy[groups == g], pp[groups == g]) for g in np.unique(groups)}


def fit(cfg, X, y, train_idx, val_idx=None, epochs=None, log=print, device="cuda"):
    """Train a model. If val_idx is given, keeps the best-val-epoch weights.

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
    loader = BatchLoader(X, y, train_idx, cfg["batch_size"], shuffle=True, seed=cfg["seed"],
                         window=cfg.get("window"))
    total = epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total,
                                                pct_start=cfg.get("warmup_frac", 0.05))
    aux_lambda = getattr(model, "aux_lambda", 0.0)
    val_groups = None
    if aux_lambda > 0 and val_idx is not None and len(val_idx):  # per-unit internal val (train labels)
        from .models.jlat import unit_groups
        val_groups = unit_groups(torch.from_numpy(np.asarray(y[np.sort(val_idx)])), WARMUP)[0].numpy()
        log({"val_unit_counts": np.bincount(val_groups, minlength=4).tolist()})
    best, best_state, best_epoch, hist = -1e9, None, epochs, []
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        parts = {"wmse": 0.0, "aux_ce": 0.0, "max_unit_resid": 0.0, "n_seq_g2": 0, "n_seq_g3": 0}
        for xb, yb, start in loader:
            xb = torch.from_numpy(xb).to(device, non_blocking=True)
            yb = torch.from_numpy(yb).to(device, non_blocking=True)
            steps = torch.arange(start, start + xb.shape[1], device=device)
            mask = (steps >= WARMUP)
            if cfg.get("window"):
                mask = mask & (torch.arange(xb.shape[1], device=device) >= cfg.get("burn_in", WARMUP))
            mask = mask[None].expand(xb.shape[0], -1)
            if aux_lambda > 0:  # d-1: wmse + lambda * joint-lattice CE (aux head is training-only)
                pred, _, hid = model(xb, return_hidden=True)
                main = loss_fn(pred, yb, mask, cfg.get("loss", "mse"))
                aux, st = model.aux.loss(hid, yb, mask, WARMUP)
                loss = main + aux_lambda * aux
                parts["wmse"] += main.item()
                parts["aux_ce"] += aux.item()
                parts["max_unit_resid"] = max(parts["max_unit_resid"], st["max_unit_resid"])
                parts["n_seq_g2"] += st["n_seq_g2"]
                parts["n_seq_g3"] += st["n_seq_g3"]
            else:
                pred, _ = model(xb)
                loss = loss_fn(pred, yb, mask, cfg.get("loss", "mse"))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            opt.step()
            sched.step()
            tot += loss.item()
            n += 1
        rec = {"epoch": ep, "loss": tot / max(n, 1), "sec": time.time() - t0}
        if aux_lambda > 0:
            rec.update(wmse=parts["wmse"] / max(n, 1), aux_ce=parts["aux_ce"] / max(n, 1),
                       max_unit_resid=parts["max_unit_resid"], n_seq_g2=parts["n_seq_g2"],
                       n_seq_g3=parts["n_seq_g3"])
        if val_idx is not None and len(val_idx):
            if val_groups is not None:
                rec["val_wp"], byg = score_internal(model, X, y, val_idx, device, groups=val_groups)
                rec["val_wp_by_unit"] = {str(UNITS[g]): v for g, v in byg.items()}
            else:
                rec["val_wp"] = score_internal(model, X, y, val_idx, device)
            if rec["val_wp"] > best:
                best, best_epoch = rec["val_wp"], ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        hist.append(rec)
        log(rec)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist, best_epoch
