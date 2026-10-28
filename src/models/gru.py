"""Vanilla stacked GRU, architecture-identical to the organizers' baseline.onnx:
GRU(112->128) -> GRU(128->128) -> Linear(128->2), raw features, no normalization.
"""
import torch
from torch import nn


class GRUBlock(nn.Module):
    def __init__(self, n_in, hidden):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)

    def forward(self, x, h):
        return self.gru(x, h)


class StackedGRU(nn.Module):
    family = "rnn_gru"

    def __init__(self, n_in=112, hidden=128, layers=2, n_out=2):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        self.blocks = nn.ModuleList([GRUBlock(n_in if i == 0 else hidden, hidden) for i in range(layers)])
        self.reg_head = nn.Linear(hidden, n_out)

    def init_state(self, batch, device):
        return [torch.zeros(1, batch, self.hidden, device=device) for _ in range(self.layers)]

    def encode(self, x, state=None):
        """x: (B, T, F). Returns (top-layer hidden sequence (B, T, H), new_state list)."""
        if state is None:
            state = self.init_state(x.shape[0], x.device)
        new = []
        for blk, h in zip(self.blocks, state):
            x, h = blk(x, h)
            new.append(h)
        return x, new

    def forward(self, x, state=None):
        """x: (B, T, F). Returns (pred (B, T, 2), new_state list)."""
        z, new = self.encode(x, state)
        return self.reg_head(z), new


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
