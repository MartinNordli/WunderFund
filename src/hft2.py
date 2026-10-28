"""hft-2: supervised move decoder on code transitions + event-time path features.

Decoder: for an instrument's price-change step s (any of its p0-p21 differs from row s-1), the input is
[z_s, z_{s-1}, z_s - z_{s-1}] with z = the instrument's 52 own columns (p0-21, v0-21, dp0-3, dv0-3), i.e.
rows s-1 and s only (causal). Two softmax heads, trained on train sequences from target changes:
    move class   = clip(dk1 - dk0, -MOVE_K, MOVE_K)      (~ twice the signed tick move)
    spread class = clip(dk0 + dk1, -SPREAD_K, SPREAD_K)  (~ spread change)
with dk = k[s] - k[s-1], k = t / u, u = the sequence's tick unit (min nonzero |t|). Inference uses
features only: the decoded value is the expected class (soft, continuous). I0 and I1 share one column
encoding (insights I-10), so the same decoder is applied to i1 transitions.
"""
import numpy as np
import torch
from torch import nn

from .hft2_engine import I1_CLIP, LAM, MOM_N, N_PATH, PATH_FEATURE_NAMES, W16, PathEngine  # noqa: F401

MOVE_K, SPREAD_K = 4, 2


def _cols(base):  # p0-21, v0-21, dp0-3, dv0-3 of one instrument (i0 base 0, i1 base 52)
    return np.r_[base:base + 22, base + 22:base + 44, base + 44:base + 48, base + 48:base + 52]


I0_COLS, I1_COLS = _cols(0), _cols(52)
NZ = len(I0_COLS)  # 52
N_DEC_IN = 3 * NZ


def event_mask(x, cols):
    """(T,) bool: the instrument's price vector (first 22 of cols) changed vs the previous row; False at row 0."""
    p = x[:, cols[:22]]
    ev = np.zeros(len(x), bool)
    ev[1:] = np.any(p[1:] != p[:-1], 1)
    return ev


def move_labels(y):
    """Integer target changes dk0, dk1 at rows 1..T-1 (length T-1), from train labels y (T, 2)."""
    y = np.asarray(y, np.float64)
    nz = np.abs(y[y != 0])
    u = nz.min() if len(nz) else 1.0
    k = np.round(y / u)
    return k[1:, 0] - k[:-1, 0], k[1:, 1] - k[:-1, 1]


def decoder_inputs(x_cur, x_prev, cols):
    a, b = x_cur[:, cols], x_prev[:, cols]
    return np.concatenate([a, b, a - b], 1).astype(np.float32)


class Decoder(nn.Module):
    def __init__(self, hidden=128, hidden2=64):
        super().__init__()
        self.register_buffer("mean", torch.zeros(N_DEC_IN))
        self.register_buffer("inv_std", torch.ones(N_DEC_IN))
        self.net = nn.Sequential(nn.Linear(N_DEC_IN, hidden), nn.ReLU(), nn.Linear(hidden, hidden2), nn.ReLU())
        self.head = nn.Linear(hidden2, 2 * MOVE_K + 1 + 2 * SPREAD_K + 1)
        self.register_buffer("mv", torch.arange(-MOVE_K, MOVE_K + 1, dtype=torch.float32))
        self.register_buffer("sv", torch.arange(-SPREAD_K, SPREAD_K + 1, dtype=torch.float32))

    def set_norm(self, mean, std):
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.inv_std.copy_(1.0 / torch.as_tensor(std, dtype=torch.float32))

    def forward(self, z):
        o = self.head(self.net((z - self.mean) * self.inv_std))
        return o[..., :2 * MOVE_K + 1], o[..., 2 * MOVE_K + 1:]

    def expected(self, z):
        lm, ls = self(z)
        return (lm.softmax(-1) * self.mv).sum(-1), (ls.softmax(-1) * self.sv).sum(-1)


# Event-time path features: definitions in src/hft2_engine.py (PathEngine is the row-by-row reference).


def _to_event_space(v, ev, e):
    """v, ev, e: (B, T). Returns (B, T+1) with V[:, k] = v at the k-th event (V[:, 0] = 0)."""
    B, T = v.shape
    out = torch.zeros(B, T + 2, dtype=v.dtype, device=v.device)
    idx = torch.where(ev, e, torch.full_like(e, T + 1))
    out.scatter_(1, idx, torch.where(ev, v, torch.zeros_like(v)))
    return out[:, :T + 1]


def _win(CS, e, n):
    return CS.gather(1, e) - CS.gather(1, (e - n).clamp_min(0))


def path_features_torch(m0, s0, ev0, m1, ev1, zt):
    """Batched (B, T) inputs: decoded i0 move m0 / spread change s0 (any value off-event), i0 event mask ev0,
    decoded i1 move m1, i1 event mask ev1, imbalance proxy zt. Returns (B, T, N_PATH) float32.
    Computed in float64."""
    m0, s0, m1, zt = (t.double() for t in (m0, s0, m1, zt))
    e0 = ev0.long().cumsum(1)
    e1 = ev1.long().cumsum(1)
    M = _to_event_space(m0, ev0, e0).cumsum(1)  # CS of moves
    mv = _to_event_space(m0, ev0, e0)
    Q = (mv * mv).cumsum(1)
    mprev = torch.cat([torch.zeros_like(mv[:, :1]), mv[:, :-1]], 1)
    A = (mv * mprev).cumsum(1)
    S = _to_event_space(s0, ev0, e0).cumsum(1)
    zprev = torch.cat([torch.zeros_like(zt[:, :1]), zt[:, :-1]], 1)
    Zm = _to_event_space(zprev * m0, ev0, e0).cumsum(1)
    Zz = _to_event_space(zprev * zprev, ev0, e0).cumsum(1)
    feats = [_win(M, e0, n) / n ** 0.5 for n in MOM_N]
    q16 = _win(Q, e0, W16)
    feats += [torch.sqrt(q16.clamp_min(0) / W16), _win(A, e0, W16) / (q16 + 0.1),
              _win(S, e0, 1), _win(S, e0, W16) / 4]
    R1 = torch.where(ev1, m1, torch.zeros_like(m1)).cumsum(1)
    R1_ev0 = _to_event_space(R1, ev0, e0)  # R1 at each i0 event row (0 before the first)
    feats.append((R1 - R1_ev0.gather(1, e0)).clamp(-I1_CLIP, I1_CLIP))
    M1 = _to_event_space(m1, ev1, e1).cumsum(1)
    feats.append(_win(M1, e1, 4) / 2)
    beta = Zm.gather(1, e0) / (Zz.gather(1, e0) + LAM)
    feats += [zt, beta * zt]
    return torch.stack(feats, -1).float()
