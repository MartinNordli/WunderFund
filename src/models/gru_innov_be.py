"""e-1: BatchEnsemble of the gru_innov 2x128 core on the batch axis of a stock GRU (Wen, Tran, Ba 2020).

K members share every GRU weight. They differ only through "fast weights" that fit around a stock
cuDNN / ONNX GRU node:
  - layer 1: a per-member input scale s_in[k] (227) and a per-member gate bias, realised as K one-hot
    columns appended to the layer-1 input (their W_ih columns are member k's input-gate bias);
  - between layers l-1 and l: a per-member scale s_hid[l-1][k] (H);
  - a per-member head Linear(H -> 2). Prediction = mean of the K heads.
The output-side scale r_k inside the cell of the paper is not possible with a stock GRU node.
Fast weights start at 1 +- init_sd with random signs ("sign") or 1 + init_sd * N(0, 1) ("normal").

Training tiles every minibatch K times along the batch axis (member-major: row k*B + b), so the
whole step stays one cuDNN call per layer. The loss is the parent's loss on each member's output,
averaged over members (train_chunks, be_loss "member"; groups of be_chunk members per backward pass with
accumulated gradients, to fit GPU memory), or on the averaged output (be_loss "mean").

Inference graph (built directly from the torch weights, src/models/gru_innov_be.py:build_graph):
features [1,K,F+K] -> GRU(K) -> Mul s_hid -> GRU(K) -> Reshape [1,K*H] -> Gemm (heads/K, mean bias).
The front-end (src/solution_innov_be.py) computes the parent's 227(+gap cell)-vector once and writes
f * s_in into the preallocated [1,K,F+K] buffer with one broadcast multiply.
"""
import json
import math

import numpy as np
import torch
from torch import nn

from ..features import E_CLIP, EVENT_GROUPS
from .gru import GRUBlock
from .gru_innov import NF, InnovGRU


def _fast_init(shape, init, sd, gen):
    if init == "sign":
        r = torch.randint(0, 2, shape, generator=gen).float() * 2 - 1
    elif init == "normal":
        r = torch.randn(shape, generator=gen)
    else:
        raise ValueError(init)
    return 1.0 + sd * r


class BEInnovGRU(InnovGRU):
    family = "rnn_gru"

    def __init__(self, hidden=128, layers=2, k=4, init="sign", init_sd=0.5, loss="member", chunk=2):
        nn.Module.__init__(self)
        self.hidden, self.layers, self.k, self.be_loss, self.chunk = hidden, layers, k, loss, chunk
        self.register_buffer("phi", torch.zeros(NF))
        self.register_buffer("c", torch.zeros(NF))
        self.register_buffer("inv_sigma", torch.ones(NF))
        self.n_feat = 2 * NF + len(EVENT_GROUPS)
        self.blocks = nn.ModuleList([GRUBlock(self.n_feat + k if i == 0 else hidden, hidden) for i in range(layers)])
        gen = torch.Generator().manual_seed(torch.initial_seed() % (2 ** 31))
        self.s_in = nn.Parameter(_fast_init((k, self.n_feat), init, init_sd, gen))
        self.s_hid = nn.Parameter(_fast_init((max(layers - 1, 1), k, hidden), init, init_sd, gen))
        bound = 1 / math.sqrt(hidden)  # nn.Linear default init, independent per member
        self.head_w = nn.Parameter(torch.empty(k, hidden, 2).uniform_(-bound, bound))
        self.head_b = nn.Parameter(torch.empty(k, 2).uniform_(-bound, bound))
        self.register_buffer("onehot", torch.eye(k))
        self.predict_batch_size = max(1, 64 // k)  # sequences per inference call (cuDNN batch = k x this)

    def init_state(self, batch, device):
        st = [torch.zeros(1, self.k * batch, self.hidden, device=device) for _ in range(self.layers)]
        st.append(torch.zeros(batch, 1, NF, device=device))  # previous row
        st.append(torch.zeros(batch, 1, 1, device=device))   # seen flag
        return st

    def members(self, x, state=None, sel=None):
        """x (B,T,112) -> per-member preds (k,B,T,2), new state; sel = optional list of member indices
        (training only, state must be None)."""
        B, T, _ = x.shape
        H, L = self.hidden, self.layers
        mem = list(range(self.k)) if sel is None else list(sel)
        K = len(mem)
        if state is None:
            state = self.init_state(B, x.device)
            if K != self.k:
                state[:L] = [s[:, :K * B] for s in state[:L]]
        h, prev, seen = state[:L], state[L], state[L + 1]
        inp, _, _ = self.features(x, prev, seen)
        s_in = self.s_in[mem]
        z = (inp.unsqueeze(0) * s_in[:, None, None, :]).reshape(K * B, T, self.n_feat)
        oh = self.onehot[mem][:, None, None, :].expand(K, B, T, self.k).reshape(K * B, T, self.k)
        z = torch.cat([z, oh], -1)
        new_h = []
        for i, blk in enumerate(self.blocks):
            if i > 0:
                z = (z.view(K, B, T, H) * self.s_hid[i - 1][mem][:, None, None, :]).view(K * B, T, H)
            z, hi = blk(z, h[i])
            new_h.append(hi)
        out = torch.einsum("kbth,kho->kbto", z.view(K, B, T, H), self.head_w[mem]) + self.head_b[mem][:, None, None, :]
        return out, [*new_h, x[:, -1:], torch.ones_like(seen)]

    def forward(self, x, state=None):
        out, st = self.members(x, state)
        return out.mean(0), st

    def train_chunks(self, x):
        """Yields (pred (k*B,T,2) member-major, tile factor k, loss weight k/K) per group of `chunk` members.
        Backward after each group bounds GPU memory; the accumulated gradient equals the all-member one.
        be_loss "mean" (loss on the averaged output) needs all members at once: one chunk, factor 1."""
        if self.be_loss == "mean":
            out, _ = self.members(x)
            yield out.mean(0), 1, 1.0
            return
        for g in range(0, self.k, self.chunk):
            sel = list(range(g, min(g + self.chunk, self.k)))
            out, _ = self.members(x, sel=sel)
            yield out.reshape(len(sel) * x.shape[0], *out.shape[2:]), len(sel), len(sel) / self.k

    @torch.no_grad()
    def diagnostics(self, X, y, idx, device, batch_size=None):
        """Internal-val WP of each member alone and pairwise rms of member predictions (rows >= 99)."""
        from ..data import WARMUP
        from ..train import weighted_pearson_np
        was = self.training
        self.eval()
        idx = np.sort(np.asarray(idx))
        batch_size = batch_size or self.predict_batch_size
        tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        parts = []
        try:
            for i in range(0, len(idx), batch_size):
                xb = torch.from_numpy(np.ascontiguousarray(X[idx[i:i + batch_size]])).to(device)
                out, _ = self.members(xb)
                parts.append(out[:, :, WARMUP:].float().cpu().numpy())
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        self.train(was)
        p = np.concatenate(parts, 1)  # (K, n, T-99, 2)
        yy = np.asarray(y[idx])[:, WARMUP:]
        fin = np.isfinite(yy)

        def wp(pp):
            return float(np.mean([weighted_pearson_np(yy[..., j][fin[..., j]], pp[..., j][fin[..., j]])
                                  for j in range(2)]))
        K = p.shape[0]
        rms = [[float(np.sqrt(np.mean((p[a] - p[b]) ** 2))) for b in range(K)] for a in range(K)]
        pair = [rms[a][b] for a in range(K) for b in range(a + 1, K)]
        return {"val_wp_members": [wp(p[k]) for k in range(K)], "pair_rms_mean": float(np.mean(pair)),
                "pair_rms_min": float(np.min(pair)), "pair_rms": rms,
                "member_rms_to_mean": [float(np.sqrt(np.mean((p[k] - p.mean(0)) ** 2))) for k in range(K)]}


def _onnx_gates(w):
    """torch GRU gate order (r, z, n) -> ONNX (z, r, h) along axis 0."""
    r, z, n = np.split(np.asarray(w, np.float32), 3, axis=0)
    return np.concatenate([z, r, n], 0)


def graph_arrays(model):
    """Lean inference arrays from a BEInnovGRU (numpy, fp32). Layer-1 input columns follow the fast path:
    [raw 112 | e 112 | one column per contiguous event cell (zero weight if the cell is no group) | K one-hot]."""
    from ..fast_innov import event_cells
    K, H = model.k, model.hidden
    groups = [tuple(g) for g in EVENT_GROUPS]
    cells = event_cells(groups)
    sd = {n: p.detach().cpu().double().numpy() for n, p in model.state_dict().items()}
    layers = []
    for i in range(model.layers):
        W = sd[f"blocks.{i}.gru.weight_ih_l0"]
        if i == 0:
            zero = np.zeros_like(W[:, :1])
            cols = [W[:, 2 * NF + groups.index(c):2 * NF + groups.index(c) + 1] if c in groups else zero
                    for c in cells]
            W = np.concatenate([W[:, :2 * NF], *cols, W[:, model.n_feat:]], 1)
        R = sd[f"blocks.{i}.gru.weight_hh_l0"]
        B = np.concatenate([_onnx_gates(sd[f"blocks.{i}.gru.bias_ih_l0"]), _onnx_gates(sd[f"blocks.{i}.gru.bias_hh_l0"])])
        layers.append((_onnx_gates(W)[None].astype(np.float32), _onnx_gates(R)[None].astype(np.float32),
                       B[None].astype(np.float32)))
    s_in = sd["s_in"]
    one = np.ones((K, 1))
    s1 = np.concatenate([s_in[:, :2 * NF]] + [s_in[:, 2 * NF + groups.index(c):2 * NF + groups.index(c) + 1]
                                              if c in groups else one for c in cells], 1)
    Wh = (sd["head_w"].reshape(K * H, 2) / K).astype(np.float32)
    bh = sd["head_b"].mean(0).astype(np.float32)
    s_hid = sd["s_hid"].astype(np.float32)[:, None]  # (L-1, 1, K, H)
    return {"layers": layers, "s1": s1.astype(np.float32), "s_hid": s_hid, "Wh": Wh, "bh": bh, "cells": cells}


def build_graph(a, K, H):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    f32 = TensorProto.FLOAT
    n_in = a["layers"][0][0].shape[-1]
    inits, nodes, ins, outs = [], [], [], []
    x = "features"
    for j, (W, R, B) in enumerate(a["layers"]):
        if j > 0:
            inits.append(numpy_helper.from_array(a["s_hid"][j - 1], f"s{j}"))
            nodes.append(helper.make_node("Mul", [x, f"s{j}"], [f"x{j}"], name=f"scale{j}"))
            x = f"x{j}"
        for k, arr in zip("WRB", (W, R, B)):
            inits.append(numpy_helper.from_array(arr, f"{k}{j}"))
        nodes.append(helper.make_node("GRU", [x, f"W{j}", f"R{j}", f"B{j}", "", f"hidden_{j}"],
                                      ["", f"next_hidden_{j}"], name=f"gru{j}", hidden_size=H,
                                      linear_before_reset=1))
        ins.append(helper.make_tensor_value_info(f"hidden_{j}", f32, [1, K, H]))
        outs.append(helper.make_tensor_value_info(f"next_hidden_{j}", f32, [1, K, H]))
        x = f"next_hidden_{j}"
    inits += [numpy_helper.from_array(np.array([1, K * H], np.int64), "shape"),
              numpy_helper.from_array(a["Wh"], "Wh"), numpy_helper.from_array(a["bh"], "bh")]
    nodes += [helper.make_node("Reshape", [x, "shape"], ["flat"], name="flat"),
              helper.make_node("Gemm", ["flat", "Wh", "bh"], ["prediction"], name="heads")]
    ins.insert(0, helper.make_tensor_value_info("features", f32, [1, K, n_in]))
    outs.insert(0, helper.make_tensor_value_info("prediction", f32, [1, 2]))
    g = helper.make_graph(nodes, "gru_innov_be", ins, outs, inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(m)
    return m


class StepWrapper(nn.Module):
    """Export: write_onnx() builds the lean BatchEnsemble graph straight from the torch weights (no
    torch.onnx trace); solution_innov_be.py runs the numpy front-end."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def state_names(self):
        return [f"hidden_{i}" for i in range(self.model.layers)]

    def write_onnx(self, path):
        import onnx
        m = self.model
        a = graph_arrays(m)
        onnx.save(build_graph(a, m.k, m.hidden), path)
        cells = a["cells"]
        k = {n: getattr(m, n).detach().cpu().tolist() for n in ("phi", "c", "inv_sigma")}
        k.update(event_groups=[list(g) for g in EVENT_GROUPS], e_clip=E_CLIP,
                 event_span=[cells[0][0], cells[-1][1]], group_starts=[c0 - cells[0][0] for c0, _ in cells],
                 be_k=m.k, s1=a["s1"].tolist())
        self._constants = k

    def solution_files(self):
        return "solution_innov_be.py", {}

    def postprocess(self, sub_dir):
        (sub_dir / "input_constants.json").write_text(json.dumps(self._constants))


def build(cfg):
    return BEInnovGRU(hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 2), k=cfg.get("be_k", 4),
                      init=cfg.get("be_init", "sign"), init_sd=cfg.get("be_init_sd", 0.5),
                      loss=cfg.get("be_loss", "member"), chunk=cfg.get("be_chunk", 2))
