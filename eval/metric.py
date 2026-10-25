"""Global Weighted Pearson (WP), reimplemented from the starter pack's METRIC.md / utils.py.

Frozen evaluation code. Parity with the official implementation is recorded in eval/PARITY.md.

Conventions (from METRIC.md): float32 inputs, float64 arithmetic, clip targets and
predictions to [-2, 2], weights = |clipped target|, correlation 0 when total weight < 1e-8
or either weighted std <= 1e-8, result clipped to [-1, 1], S = mean over the two targets.
Rows are pooled globally across sequences, never averaged per sequence.
"""
from __future__ import annotations

import numpy as np

CLIP = 2.0
EPS = 1e-8
N_TARGETS = 2


def weighted_pearson(target, prediction) -> float:
    """Exact port of utils.weighted_pearson (two-pass, centered)."""
    y = np.clip(np.asarray(target, dtype=np.float32), -CLIP, CLIP).astype(np.float64)
    p = np.clip(np.asarray(prediction, dtype=np.float32), -CLIP, CLIP).astype(np.float64)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("expected equal one-dimensional arrays")
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("nonfinite values")
    w = np.abs(y)
    total = w.sum()
    if total < EPS:
        return 0.0
    yc = y - np.sum(w * y) / total
    pc = p - np.sum(w * p) / total
    cov = np.sum(w * yc * pc) / total
    sy = np.sqrt(np.sum(w * yc**2) / total)
    sp = np.sqrt(np.sum(w * pc**2) / total)
    if sy <= EPS or sp <= EPS:
        return 0.0
    return float(np.clip(cov / (sy * sp), -1.0, 1.0))


def global_wp(targets, predictions, mask) -> dict:
    """targets, predictions: (N, 2); mask: (N,) bool = need_prediction & is_scored."""
    y = np.asarray(targets, dtype=np.float32)
    p = np.asarray(predictions, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    if y.ndim != 2 or y.shape[1] != N_TARGETS or p.shape != y.shape or m.shape != (len(y),):
        raise ValueError("expected (N,2) targets/predictions and (N,) mask")
    if not m.any():
        raise ValueError("no rows selected by the scoring mask")
    if not np.isfinite(p[m]).all():
        raise ValueError("nonfinite prediction on a scored row")
    rho = [weighted_pearson(y[m, k], p[m, k]) for k in range(N_TARGETS)]
    return {"t0": rho[0], "t1": rho[1], "score": float(np.mean(rho)), "rows": int(m.sum())}


# ---------------------------------------------------------------------------
# Per-sequence sufficient statistics for fast (block) bootstrap.
# stats[s, k] = [W, Swy, Swp, Swyy, Swpp, Swyp] for sequence s and target k, float64.
# Means are shifted by a fixed global reference (the full-sample weighted means) before
# accumulating second moments, which keeps the raw-moment formula numerically stable.
# ---------------------------------------------------------------------------

def seq_stats(targets, predictions, mask, seq_index, n_seq, ref=None):
    """targets/predictions (N,2), mask (N,), seq_index (N,) in [0, n_seq).

    Returns (stats (n_seq, 2, 6), ref (2, 2)) where ref holds the shift (mean_y, mean_p).
    """
    y = np.clip(np.asarray(targets, dtype=np.float32), -CLIP, CLIP).astype(np.float64)
    p = np.clip(np.asarray(predictions, dtype=np.float32), -CLIP, CLIP).astype(np.float64)
    m = np.asarray(mask, dtype=bool)
    y, p, si = y[m], p[m], np.asarray(seq_index)[m]
    if ref is None:
        ref = np.zeros((N_TARGETS, 2))
        for k in range(N_TARGETS):
            w = np.abs(y[:, k])
            tw = w.sum()
            if tw > 0:
                ref[k] = (np.sum(w * y[:, k]) / tw, np.sum(w * p[:, k]) / tw)
    stats = np.zeros((n_seq, N_TARGETS, 6))
    for k in range(N_TARGETS):
        w = np.abs(y[:, k])
        yy = y[:, k] - ref[k, 0]
        pp = p[:, k] - ref[k, 1]
        for j, v in enumerate((w, w * yy, w * pp, w * yy * yy, w * pp * pp, w * yy * pp)):
            stats[:, k, j] = np.bincount(si, weights=v, minlength=n_seq)
    return stats, ref


def score_from_stats(stats, counts=None):
    """stats (n_seq, 2, 6); counts (B, n_seq) resampling multiplicities or None.

    Returns per-target rho (B, 2) (or (2,)) and S (B,) (or scalar).
    """
    if counts is None:
        agg = stats.sum(0)[None]
    else:
        agg = np.einsum("bs,skj->bkj", counts, stats)
    W, Sy, Sp, Syy, Spp, Syp = (agg[..., j] for j in range(6))
    with np.errstate(invalid="ignore", divide="ignore"):
        my, mp = Sy / W, Sp / W
        cov = Syp / W - my * mp
        vy = np.maximum(Syy / W - my * my, 0.0)
        vp = np.maximum(Spp / W - mp * mp, 0.0)
        sy, sp = np.sqrt(vy), np.sqrt(vp)
        rho = cov / (sy * sp)
    bad = (W < EPS) | (sy <= EPS) | (sp <= EPS) | ~np.isfinite(rho)
    rho = np.where(bad, 0.0, np.clip(rho, -1.0, 1.0))
    S = rho.mean(-1)
    if counts is None:
        return rho[0], float(S[0])
    return rho, S


def bootstrap_counts(n_seq, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_seq, np.full(n_seq, 1.0 / n_seq), size=n_boot).astype(np.float64)


def group_bootstrap_counts(groups, n_boot=2000, seed=0):
    """Resample whole groups (e.g. chains of adjacent sequences); returns per-sequence multiplicities."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    return bootstrap_counts(inv.max() + 1, n_boot, seed)[:, inv]


def paired_bootstrap(stats_a, stats_b, n_boot=2000, seed=0, alpha=0.05, groups=None):
    """Paired bootstrap of S(a) - S(b) on identical rows, over sequences or over groups of sequences.

    Both stats arrays must be built over the same rows with the same ref shift.
    """
    if groups is None:
        counts = bootstrap_counts(stats_a.shape[0], n_boot, seed)
    else:
        counts = group_bootstrap_counts(groups, n_boot, seed)
    _, sa = score_from_stats(stats_a, counts)
    _, sb = score_from_stats(stats_b, counts)
    d = sa - sb
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "sd": float(d.std(ddof=1)),
            "n_boot": n_boot, "unit": "sequence" if groups is None else "group"}
