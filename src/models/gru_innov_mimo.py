"""e-2: MIMO superposed members (Havasi et al. 2021, https://arxiv.org/abs/2010.06610) on gru_innov.

Training: each example is K independently drawn training sequences (src/data.MimoBatchLoader). Every slot
runs the parent's causal front-end ([x | e | bits], 227 wide, shared AR(1) constants); the K vectors are
concatenated slot-major into layer 1 (input K*227) of a 2xH GRU whose head emits K x 2 outputs, head k
trained on slot k's labels (src/train.py). At test time every slot sees the same row, and the input of a
GRU enters only through W_ih x + b_ih, so W_ih [x; x; x] = (W_a + W_b + W_c) x: collapse() returns an
exactly equivalent plain InnovGRU (227 inputs, head = mean of the K heads), which is what is predicted
with and exported (the parent's fast path, same graph shape).
"""
import numpy as np
import torch
from torch import nn

from ..features import EVENT_GROUPS
from . import gru_innov
from .gru_innov import NF, InnovGRU

StepWrapper = gru_innov.StepWrapper  # the export always sees the collapsed InnovGRU
N_IN = 2 * NF + len(EVENT_GROUPS)


class MimoInnovGRU(nn.Module):
    family = "rnn_gru"

    def __init__(self, hidden=128, layers=2, n_slots=3, rho=0.4):
        super().__init__()
        self.hidden, self.layers, self.n_slots, self.rho = hidden, layers, n_slots, rho
        self.front = InnovGRU(hidden=hidden, layers=layers)  # holds the constants (and the front-end)
        self.front.gru = None
        self.grus = nn.ModuleList([nn.GRU(n_slots * N_IN if i == 0 else hidden, hidden, batch_first=True)
                                   for i in range(layers)])
        self.reg_head = nn.Linear(hidden, 2 * n_slots)
        self.eval_head = None  # None: mean of the heads; k: head k alone (repeated input only)

    def fit_constants(self, X, idx, seed=0):
        return self.front.fit_constants(X, idx, seed=seed)

    def forward(self, x, state=None):
        """x (B, T, K, 112): K slots -> pred (B, T, K, 2).
        x (B, T, 112): the same row in every slot -> mean head (or head eval_head), (B, T, 2)."""
        assert state is None, "MIMO model runs whole sequences only (export uses collapse())"
        rep = x.ndim == 3
        if rep:
            x = x[:, :, None].expand(-1, -1, self.n_slots, -1)
        B, T, K, F = x.shape
        assert K == self.n_slots
        xs = x.permute(0, 2, 1, 3).reshape(B * K, T, F)
        z = torch.zeros(B * K, 1, F, device=x.device, dtype=x.dtype)
        inp, _, _ = self.front.features(xs, z, z[..., :1])
        h = inp.reshape(B, K, T, N_IN).permute(0, 2, 1, 3).reshape(B, T, K * N_IN)
        for g in self.grus:
            h, _ = g(h)
        pred = self.reg_head(h).reshape(B, T, K, 2)
        if not rep:
            return pred, None
        return (pred.mean(2) if self.eval_head is None else pred[:, :, self.eval_head]), None

    @torch.no_grad()
    def collapse(self):
        """Exact single-slot InnovGRU for repeated input: layer-1 input weights summed over the slot
        blocks, head = mean of the K heads."""
        m = InnovGRU(hidden=self.hidden, layers=self.layers).to(self.reg_head.weight.device)
        for n in ("phi", "c", "inv_sigma"):
            getattr(m, n).copy_(getattr(self.front, n))
        for i, (src, dst) in enumerate(zip(self.grus, m.gru.blocks)):
            sd = {k: v.clone() for k, v in src.state_dict().items()}
            if i == 0:
                w = sd["weight_ih_l0"]
                sd["weight_ih_l0"] = w.reshape(w.shape[0], self.n_slots, N_IN).sum(1)
            dst.gru.load_state_dict(sd)
        w = self.reg_head.weight.reshape(self.n_slots, 2, self.hidden)
        m.gru.reg_head.weight.copy_(w.mean(0))
        m.gru.reg_head.bias.copy_(self.reg_head.bias.reshape(self.n_slots, 2).mean(0))
        return m


def build(cfg):
    return MimoInnovGRU(hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 2),
                        n_slots=cfg.get("mimo_k", 3), rho=cfg.get("mimo_rho", 0.4))


def build_deploy(cfg):
    """What ckpt/model.pt holds and what is exported: the collapsed InnovGRU."""
    return InnovGRU(hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 2))


def post_fit(model, X, y, val_idx, log, score_internal, predict, device="cuda"):
    """Diagnostics on internal val, then collapse. Returns (collapsed model, info dict)."""
    info = {}
    if val_idx is not None and len(val_idx):
        heads = []
        for k in range(model.n_slots):
            model.eval_head = k
            heads.append(score_internal(model, X, y, val_idx, device))
        model.eval_head = None
        info["val_wp_heads_final"] = heads
        info["val_wp_mimo_mean_final"] = score_internal(model, X, y, val_idx, device)
    col = model.collapse().to(device)
    if val_idx is not None and len(val_idx):
        info["val_wp_collapsed_final"] = score_internal(col, X, y, val_idx, device)
        chk = np.sort(np.asarray(val_idx))[:32]
        a = predict(model, X, chk, device=device)
        b = predict(col, X, chk, device=device)
        info["collapse_parity_max_abs"] = float(np.abs(a - b).max())
    log({"mimo_post_fit": info})
    return col, info
