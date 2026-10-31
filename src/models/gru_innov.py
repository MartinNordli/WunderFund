"""sig-4: the parent's 2x128 GRU with pre-whitened innovation inputs and exact event bits.

GRU input per row = [raw 112 | innovations e (112) | 3 event bits] = 227. (The a2/a3 deconvolved
drivers of the idea were not added: the precheck found no information beyond these inputs.)
See src/features.py for the definitions. In training/batched prediction the front-end runs in torch;
the constants (phi, c, sigma) are buffers saved in model.pt, and the previous row and a "seen" flag
are explicit states (zero at the start of a sequence). The submission runs the same front-end row by
row in numpy (src/solution_innov.py, constants in input_constants.json, previous-row state reset at
every new seq_ix) and feeds the 227-vector to the ONNX GRU core.
"""
import json

import numpy as np
import torch
from torch import nn

from ..features import E_CLIP, EVENT_GROUPS, SENT_SPAN, SENT_THR, fit_ar1
from .gru import StackedGRU

NF = 112


class InnovGRU(nn.Module):
    family = "rnn_gru"

    def __init__(self, hidden=128, layers=2, sentinel=False):
        super().__init__()
        self.hidden, self.layers, self.sentinel = hidden, layers, sentinel
        self.n_sent = SENT_SPAN[1] - SENT_SPAN[0] if sentinel else 0
        self.register_buffer("phi", torch.zeros(NF))
        self.register_buffer("c", torch.zeros(NF))
        self.register_buffer("inv_sigma", torch.ones(NF))
        n_in = 2 * NF + len(EVENT_GROUPS) + self.n_sent
        self.gru = StackedGRU(n_in=n_in, hidden=hidden, layers=layers)

    def fit_constants(self, X, idx, seed=0):
        k = fit_ar1(X, idx, seed=seed, sentinel=self.sentinel)
        dev = self.phi.device
        self.phi.copy_(torch.from_numpy(k["phi"]).to(dev))
        self.c.copy_(torch.from_numpy(k["c"]).to(dev))
        self.inv_sigma.copy_(torch.from_numpy((np.float32(1) / k["sigma"]).astype(np.float32)).to(dev))
        return k

    def init_state(self, batch, device):
        st = self.gru.init_state(batch, device)
        st.append(torch.zeros(batch, 1, NF, device=device))  # previous row (sentinel-filled)
        st.append(torch.zeros(batch, 1, 1, device=device))   # seen flag (0 at the first row)
        return st

    def fill(self, x, prev):
        """Sentinel hygiene: SENT_SPAN columns forward-filled with the last non-sentinel value (prev
        carries the previous filled row; 0 at the start). Returns (filled x, sentinel bits float)."""
        lo, hi = SENT_SPAN
        xs = x[..., lo:hi]
        s = xs <= SENT_THR
        T = x.shape[1]
        cand = torch.cat([prev[..., lo:hi], xs], 1)  # position 0 = previous filled value
        pos = torch.arange(1, T + 1, device=x.device).view(1, T, 1).expand_as(xs)
        src = torch.cummax(torch.where(s, torch.zeros_like(pos), pos), 1).values
        filled = torch.gather(cand, 1, src)
        return torch.cat([x[..., :lo], filled, x[..., hi:]], -1), s.to(x.dtype)

    def features(self, x, prev, seen):
        """x (B,T,112), prev (B,1,112), seen (B,1,1) -> (B,T,F), last row, new seen.
        With sentinel hygiene, x must already be filled (self.fill) and the bits are appended by forward."""
        B, T, _ = x.shape
        prev_seq = torch.cat([prev, x[:, :-1]], 1)
        seen_seq = torch.cat([seen, torch.ones(B, T - 1, 1, device=x.device, dtype=x.dtype)], 1)
        e = torch.clamp((x - self.phi * prev_seq - self.c) * self.inv_sigma, -E_CLIP, E_CLIP) * seen_seq
        bits = [(x[..., a:b] != prev_seq[..., a:b]).float().amax(-1, keepdim=True) * seen_seq
                for a, b in EVENT_GROUPS]
        return torch.cat([x, e, *bits], -1), prev_seq, seen_seq

    def forward(self, x, state=None):
        if state is None:
            state = self.init_state(x.shape[0], x.device)
        L = self.layers
        h, prev, seen = state[:L], state[L], state[L + 1]
        inp, x = self.assemble(x, prev, seen)
        pred, new_h = self.gru(inp, h)
        return pred, [*new_h, x[:, -1:], torch.ones_like(seen)]

    def assemble(self, x, prev, seen):
        """Full GRU input (B,T,n_in) and the (filled) x whose last row is the next prev state."""
        if not self.sentinel:
            return self.features(x, prev, seen)[0], x
        x, s = self.fill(x, prev)
        inp = self.features(x, prev, seen)[0]
        lo, hi = SENT_SPAN
        e_s = inp[..., NF + lo:NF + hi] * (1 - s)
        return torch.cat([inp[..., :NF + lo], e_s, inp[..., NF + hi:], s], -1), x


class StepWrapper(nn.Module):
    """ONNX export: only the recurrent core (input = the assembled 227-vector), leaned by postprocess()
    (src/fast_innov.py). The causal front-end (innovations + event bits) runs in numpy in
    src/solution_innov_fast.py with the constants from input_constants.json; a node-per-op ONNX
    front-end cost ~18 us/row of ORT op overhead."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features, *hidden):
        pred, new = self.model.gru(features, list(hidden))
        return (pred, *new)

    def example_inputs(self):
        return (torch.zeros(1, 1, 2 * NF + len(EVENT_GROUPS) + self.model.n_sent),
                *self.model.gru.init_state(1, "cpu"))

    def state_names(self):
        return [f"hidden_{i}" for i in range(self.model.layers)]

    def solution_files(self):
        k = {n: getattr(self.model, n).detach().cpu().tolist() for n in ("phi", "c", "inv_sigma")}
        k.update(event_groups=[list(g) for g in EVENT_GROUPS], e_clip=E_CLIP)
        if self.model.sentinel:
            k.update(sentinel_span=list(SENT_SPAN), sentinel_thr=SENT_THR)
        self._constants = k
        return "solution_innov_fast.py", {}

    def postprocess(self, sub_dir):
        """Swap the torch export for the lean core and write the constants (src/fast_innov.py)."""
        from ..fast_innov import leanify
        self._constants.update(leanify(str(sub_dir / "model.onnx"), NF, list(EVENT_GROUPS), self.model.n_sent))
        (sub_dir / "input_constants.json").write_text(json.dumps(self._constants))


def build(cfg):
    return InnovGRU(hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 2), sentinel=cfg.get("sentinel", False))
