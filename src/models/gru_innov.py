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

from ..features import E_CLIP, EVENT_GROUPS, fit_ar1
from .gru import StackedGRU

NF = 112
I1_VOL = (74, 96)  # i1_v0..i1_v21 (data/dev/meta.json feature order)


class InnovGRU(nn.Module):
    family = "rnn_gru"

    def __init__(self, hidden=128, layers=2, aug=None):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        # adj-3 training-only input masking (speckle + column dropout); None/zeros = off.
        self.aug = aug or {}
        self._gen = None
        self.register_buffer("phi", torch.zeros(NF))
        self.register_buffer("c", torch.zeros(NF))
        self.register_buffer("inv_sigma", torch.ones(NF))
        n_in = 2 * NF + len(EVENT_GROUPS)
        self.gru = StackedGRU(n_in=n_in, hidden=hidden, layers=layers)

    def fit_constants(self, X, idx, seed=0):
        k = fit_ar1(X, idx, seed=seed)
        dev = self.phi.device
        self.phi.copy_(torch.from_numpy(k["phi"]).to(dev))
        self.c.copy_(torch.from_numpy(k["c"]).to(dev))
        self.inv_sigma.copy_(torch.from_numpy((np.float32(1) / k["sigma"]).astype(np.float32)).to(dev))
        return k

    def init_state(self, batch, device):
        st = self.gru.init_state(batch, device)
        st.append(torch.zeros(batch, 1, NF, device=device))  # previous row
        st.append(torch.zeros(batch, 1, 1, device=device))   # seen flag (0 at the first row)
        return st

    def features(self, x, prev, seen):
        """x (B,T,112), prev (B,1,112), seen (B,1,1) -> (B,T,F), last row, new seen."""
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
        inp, prev_seq, seen_seq = self.features(x, prev, seen)
        if self.training and any(self.aug.get(k, 0) > 0 for k in ("speckle_p", "col_drop_p", "i1vol_drop_p")):
            inp = self.mask_inputs(inp)
        pred, new_h = self.gru(inp, h)
        return pred, [*new_h, x[:, -1:], torch.ones_like(seen)]


    def mask_inputs(self, inp):
        """adj-3, training only: zero x/e elements (never the event bits), applied after the
        innovations were computed from the clean x. Per element/row with p = speckle_p; per sequence
        (batch row; window=None means one whole sequence) per column with p = col_drop_p; and the
        i1-volume x+e block as a unit per sequence with p = i1vol_drop_p. No rescaling (0 = the
        normal-scale mean of x and 'no innovation' for e). Uses its own generator so the global RNG
        (and hence everything else) is unchanged."""
        B, T, _ = inp.shape
        dev = inp.device
        if self._gen is None or self._gen.device != dev:
            self._gen = torch.Generator(device=dev)
            self._gen.manual_seed(int(self.aug.get("seed", 0)) + 7919)
        g, a = self._gen, self.aug
        keep = torch.ones(B, T, 2 * NF, device=dev, dtype=torch.bool)
        if a.get("speckle_p", 0) > 0:
            keep &= torch.rand(B, T, 2 * NF, device=dev, generator=g) >= a["speckle_p"]
        col = torch.ones(B, 1, 2 * NF, device=dev, dtype=torch.bool)
        if a.get("col_drop_p", 0) > 0:
            col &= torch.rand(B, 1, 2 * NF, device=dev, generator=g) >= a["col_drop_p"]
        if a.get("i1vol_drop_p", 0) > 0:
            blk = torch.rand(B, 1, 1, device=dev, generator=g) >= a["i1vol_drop_p"]
            for off in (0, NF):
                col[..., off + I1_VOL[0]:off + I1_VOL[1]] &= blk
        keep &= col
        return torch.cat([inp[..., :2 * NF] * keep.to(inp.dtype), inp[..., 2 * NF:]], -1)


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
        return (torch.zeros(1, 1, 2 * NF + len(EVENT_GROUPS)), *self.model.gru.init_state(1, "cpu"))

    def state_names(self):
        return [f"hidden_{i}" for i in range(self.model.layers)]

    def solution_files(self):
        k = {n: getattr(self.model, n).detach().cpu().tolist() for n in ("phi", "c", "inv_sigma")}
        k.update(event_groups=[list(g) for g in EVENT_GROUPS], e_clip=E_CLIP)
        self._constants = k
        return "solution_innov_fast.py", {}

    def postprocess(self, sub_dir):
        """Swap the torch export for the lean core and write the constants (src/fast_innov.py)."""
        from ..fast_innov import leanify
        self._constants.update(leanify(str(sub_dir / "model.onnx"), NF, list(EVENT_GROUPS)))
        (sub_dir / "input_constants.json").write_text(json.dumps(self._constants))


def build(cfg):
    aug = {k: cfg[k] for k in ("speckle_p", "col_drop_p", "i1vol_drop_p") if cfg.get(k)}
    if aug:
        aug["seed"] = cfg.get("seed", 0)
    return InnovGRU(hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 2), aug=aug)
