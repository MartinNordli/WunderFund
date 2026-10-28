"""d-1: train-only joint tick-lattice auxiliary for the coarse-tick unit groups.

For train sequences in the 0.46854 and 0.65687 unit groups (group found from the sequence's own train
labels, exactly as eval/run_eval.py seq_units does), a linear head on the layer-2 GRU state predicts
a categorical over the joint cell (k0, k1) = (round(clip(y0)/u), round(clip(y1)/u)), |k| <= K
(K = 4 -> 81 cells, K = 3 -> 49 cells; the metric clip at +-2 bounds k), one softmax per group.
Cross-entropy is weighted per row by (|clip y0| + |clip y1|) / 2 and taken on rows s >= 99 only.
The head is training-only: it is never exported (StepWrapper uses model.gru only).
"""
import torch
from torch import nn
from torch.nn import functional as F

UNITS = (0.12543, 0.24133, 0.46854, 0.65687)
AUX_GROUPS = ((2, 4), (3, 3))  # (unit-group index, K)
CLIP = 2.0


@torch.no_grad()
def unit_groups(y, warmup):
    """Per-sequence unit group from labels. y (B, T, 2) -> (group (B,) long, best residual (B,)).
    Mirrors eval/run_eval.py seq_units: mean |t/u - round(t/u)| over the nonzero targets of rows >= warmup."""
    t = torch.nan_to_num(y[:, warmup:].double(), nan=0.0)
    nz = (t != 0).double()
    n = nz.sum((1, 2)).clamp_min(1.0)
    res = torch.stack([((t / u - torch.round(t / u)).abs() * nz).sum((1, 2)) / n for u in UNITS], 1)
    best, g = res.min(1)
    return g, best


class JointLatticeAux(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.sizes = [(2 * K + 1) ** 2 for _, K in AUX_GROUPS]
        self.head = nn.Linear(hidden, sum(self.sizes))  # one masked head: a slice + softmax per group

    def loss(self, h, y, mask, warmup):
        """h (B, T, H) layer-2 states, y (B, T, 2) raw labels, mask (B, T) bool (rows >= warmup).
        Returns (weighted CE pooled over the aux rows of the batch, stats dict)."""
        g, best = unit_groups(y, warmup)
        fin = torch.isfinite(y).all(-1)
        yc = torch.nan_to_num(y, nan=0.0).clamp(-CLIP, CLIP)
        w = 0.5 * yc.abs().sum(-1) * mask.float() * fin.float()
        num = h.new_zeros(())
        den = h.new_zeros(())
        off = 0
        stats = {"max_unit_resid": float(best.max())}
        for (gi, K), C in zip(AUX_GROUPS, self.sizes):
            sel = g == gi
            stats[f"n_seq_g{gi}"] = int(sel.sum())
            if sel.any():
                logits = F.linear(h[sel], self.head.weight[off:off + C], self.head.bias[off:off + C])
                k = torch.round(yc[sel].double() / UNITS[gi]).long().clamp(-K, K) + K
                cell = k[..., 0] * (2 * K + 1) + k[..., 1]
                ce = F.cross_entropy(logits.reshape(-1, C).float(), cell.reshape(-1), reduction="none")
                ws = w[sel].reshape(-1)
                num = num + (ce * ws).sum()
                den = den + ws.sum()
            off += C
        return num / den.clamp_min(1e-8), stats
