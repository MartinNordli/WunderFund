"""Stacked GRU trunk with a discrete lattice head (idea sig-1).

Targets are t = u_g * k with one of 4 per-sequence units u_g and integer k. The head predicts
  - P(g | x_<=t): a 4-way unit-group distribution,
  - p_j(k | g, x_<=t): one categorical over k per target j in {t0, t1} and per group g,
    truncated at K_g = ceil(2 / u_g) so the top class maps exactly to clip(u_g k) = +/-2.
forward() returns the metric-optimal decode (I-1), the |y|-weighted conditional mean:
  f_j = sum_g P(g) sum_k p_j(k|g) |y_c| y_c / sum_g P(g) sum_k p_j(k|g) |y_c|,  y_c = clip(u_g k).
decode_mode = "ep" gives the plain expectation E_P[y_c] instead (ablation only).
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .gru import GRUBlock, StepWrapper  # noqa: F401  (StepWrapper reused for ONNX export)

UNITS = (0.12543, 0.24133, 0.46854, 0.65687)
CLIP = 2.0
KMAX = tuple(int(math.ceil(CLIP / u - 1e-9)) for u in UNITS)  # (16, 9, 5, 4)
NC = 2 * max(KMAX) + 1  # padded classes per (target, group): 33
NG = len(UNITS)
DEN_EPS = 1e-6


def class_values():
    """(G, NC) clipped target value per padded class, and (G, NC) validity mask."""
    vals = torch.zeros(NG, NC)
    valid = torch.zeros(NG, NC, dtype=torch.bool)
    for g, (u, K) in enumerate(zip(UNITS, KMAX)):
        k = torch.arange(-K, K + 1, dtype=torch.float64)
        vals[g, : 2 * K + 1] = (u * k).clamp(-CLIP, CLIP).float()
        valid[g, : 2 * K + 1] = True
    return vals, valid


@torch.no_grad()
def unit_groups(y, eps=1e-6):
    """Identify each sequence's unit from its labels. y: (B, T, 2) tensor.
    Returns (group (B,) long, residual (B, G) mean |t/u - round(t/u)| over nonzero targets)."""
    y = y.double()
    nz = (y.abs() > eps).double()
    n = nz.sum((1, 2)).clamp_min(1.0)
    res = []
    for u in UNITS:
        q = y / u
        res.append(((q - q.round()).abs() * nz).sum((1, 2)) / n)
    res = torch.stack(res, 1)
    return res.argmin(1), res


def lattice_labels(y, group):
    """k-class index per row and target for the sequence's group. y (B,T,2), group (B,) -> (B,T,2) long."""
    u = torch.tensor(UNITS, device=y.device, dtype=torch.float64)[group][:, None, None]
    K = torch.tensor(KMAX, device=y.device)[group][:, None, None]
    k = torch.round(y.double() / u).long()
    k = torch.maximum(torch.minimum(k, K), -K)
    return k + K


class LatticeGRU(nn.Module):
    family = "rnn_gru"

    def __init__(self, n_in=112, hidden=128, layers=2):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        self.blocks = nn.ModuleList([GRUBlock(n_in if i == 0 else hidden, hidden) for i in range(layers)])
        self.head = nn.Linear(hidden, NG + 2 * NG * NC)
        vals, valid = class_values()
        self.register_buffer("vals", vals, persistent=False)                       # (G, NC)
        self.register_buffer("absvals", vals.abs(), persistent=False)
        self.register_buffer("wvals", vals.abs() * vals, persistent=False)
        self.register_buffer("pad", torch.where(valid, 0.0, -1e4), persistent=False)
        self.decode_mode = "fstar"

    def init_state(self, batch, device):
        return [torch.zeros(1, batch, self.hidden, device=device) for _ in range(self.layers)]

    def trunk(self, x, state=None):
        if state is None:
            state = self.init_state(x.shape[0], x.device)
        new = []
        for blk, h in zip(self.blocks, state):
            x, h = blk(x, h)
            new.append(h)
        return x, new

    def logits(self, h):
        """h (..., H) -> group logits (..., G), class logits (..., 2, G, NC) with padding masked."""
        z = self.head(h)
        lg = z[..., :NG]
        lk = z[..., NG:].reshape(*z.shape[:-1], 2, NG, NC) + self.pad
        return lg, lk

    def decode(self, lg, lk, mode="fstar"):
        pg = torch.softmax(lg, -1)[..., None, :, None]      # (..., 1, G, 1)
        w = pg * torch.softmax(lk, -1)                        # (..., 2, G, NC)
        if mode == "ep":
            return (w * self.vals).sum((-1, -2))
        num = (w * self.wvals).sum((-1, -2))
        den = (w * self.absvals).sum((-1, -2))
        return num / den.clamp_min(DEN_EPS)

    def forward(self, x, state=None):
        """x: (B, T, F). Returns (decoded pred (B, T, 2), new_state list)."""
        h, new = self.trunk(x, state)
        lg, lk = self.logits(h)
        return self.decode(lg, lk, self.decode_mode), new

    def loss(self, x, y, mask):
        """Plain CE on required rows: CE(group) + CE(k0 | true g) + CE(k1 | true g)."""
        h, _ = self.trunk(x)
        group, _ = unit_groups(y)
        lg, lk = self.logits(h[mask])                         # rows: (N, ...)
        B, T = mask.shape
        g_row = group[:, None].expand(B, T)[mask]             # (N,)
        kl = lattice_labels(y, group)[mask]                   # (N, 2)
        ce_g = F.cross_entropy(lg, g_row)
        lk_true = lk[torch.arange(len(g_row), device=lk.device), :, g_row]  # (N, 2, NC)
        ce_k = F.cross_entropy(lk_true.reshape(-1, NC), kl.reshape(-1), reduction="none").view(-1, 2).mean(0)
        return ce_g + ce_k.sum(), {"ce_g": ce_g.item(), "ce_k0": ce_k[0].item(), "ce_k1": ce_k[1].item()}


def build(cfg):
    return LatticeGRU(n_in=112, hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 2))
