"""Vanilla stacked GRU, architecture-identical to the organizers' baseline.onnx:
GRU(112->128) -> GRU(128->128) -> Linear(128->2), raw features, no normalization.
"""
import torch
import torch.nn.functional as F
from torch import nn


class GRUBlock(nn.Module):
    def __init__(self, n_in, hidden):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)

    def forward(self, x, h, weight_drop=0.0):
        if not (self.training and weight_drop > 0):
            return self.gru(x, h)
        # Recurrent DropConnect (AWD-LSTM weight-drop): one Bernoulli(1-p) mask on weight_hh per call
        # (= per minibatch), scaled by 1/(1-p). Functional substitution into the same cuDNN kernel, so
        # full-sequence BPTT keeps its speed; inference (eval) uses the full matrix.
        g = self.gru
        w = [g.weight_ih_l0, F.dropout(g.weight_hh_l0, weight_drop, training=True), g.bias_ih_l0, g.bias_hh_l0]
        out, hn = torch._VF.gru(x, h, w, True, 1, 0.0, True, False, True)
        return out, hn


class StackedGRU(nn.Module):
    family = "rnn_gru"

    def __init__(self, n_in=112, hidden=128, layers=2, n_out=2, weight_drop=0.0, locked_drop=0.0):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        self.weight_drop, self.locked_drop = weight_drop, locked_drop  # training-only regularisers
        self.blocks = nn.ModuleList([GRUBlock(n_in if i == 0 else hidden, hidden) for i in range(layers)])
        self.reg_head = nn.Linear(hidden, n_out)

    def init_state(self, batch, device):
        return [torch.zeros(1, batch, self.hidden, device=device) for _ in range(self.layers)]

    def forward(self, x, state=None):
        """x: (B, T, F). Returns (pred (B, T, 2), new_state list)."""
        if state is None:
            state = self.init_state(x.shape[0], x.device)
        new = []
        for i, (blk, h) in enumerate(zip(self.blocks, state)):
            if i > 0 and self.training and self.locked_drop > 0:
                # Locked (variational) dropout between layers: one mask per sequence, constant over time.
                keep = 1.0 - self.locked_drop
                x = x * torch.bernoulli(torch.full_like(x[:, :1], keep)) / keep
            x, h = blk(x, h, self.weight_drop)
            new.append(h)
        return self.reg_head(x), new


class StepWrapper(nn.Module):
    """ONNX export wrapper: one row in, one row out, explicit hidden states."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features, *hidden):
        pred, new = self.model(features, list(hidden))
        return (pred, *new)

    def example_inputs(self):
        h = [torch.zeros(1, 1, self.model.hidden) for _ in range(self.model.layers)]
        return (torch.zeros(1, 1, 112), *h)

    def state_names(self):
        return [f"hidden_{i}" for i in range(self.model.layers)]


def build(cfg):
    return StackedGRU(n_in=112, hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 2))
