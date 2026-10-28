"""hft-2: the parent's innovation GRU (gru_innov: [x | e | 3 bits] = 227) plus N_PATH = 13 event-time path
features from a supervised move decoder (src/hft2.py) -> GRU input 240.

Training order in fit_constants (train sequences only, never the internal val):
  1. AR(1) innovation constants (unchanged parent code).
  2. Move decoder: an MLP on i0 price-change transitions (rows s-1, s), labels from the target changes.
  3. Imbalance proxy z_t = w.x_t + b: ridge of the next i0 move (true label) on x at the row before each event.
Decoder and z are then frozen (buffers / no grad) while the GRU trains. In forward the decoder runs on every
row (only event rows are read), and path_features_torch integrates the decoded moves in event time.
forward supports full sequences only (state=None), which is all training and batched prediction use.
The submission runs the same front-end row by row in numpy (src/solution_hft2.py).
"""
import json
import time

import numpy as np
import torch
from torch import nn

from .. import hft2
from ..features import EVENT_GROUPS
from .gru import StackedGRU
from .gru_innov import NF, InnovGRU, StepWrapper as InnovStep


class HftGRU(InnovGRU):
    family = "rnn_gru"
    needs_labels = True

    def __init__(self, hidden=128, layers=2, dec_seqs=500, dec_epochs=4):
        super().__init__(hidden, layers)
        self.dec_seqs, self.dec_epochs = dec_seqs, dec_epochs
        self.decoder = hft2.Decoder()
        self.register_buffer("zw", torch.zeros(NF))
        self.register_buffer("zb", torch.zeros(()))
        self.gru = StackedGRU(n_in=2 * NF + len(EVENT_GROUPS) + hft2.N_PATH, hidden=hidden, layers=layers)
        self.i0c = torch.as_tensor(hft2.I0_COLS)
        self.i1c = torch.as_tensor(hft2.I1_COLS)

    # ---------------------------------------------------------------- constants (train sequences only)
    def fit_constants(self, X, idx, Y=None, seed=0, log=print):
        k = super().fit_constants(X, idx, seed=seed)
        if Y is None:
            return k
        t0 = time.time()
        rng = np.random.default_rng(seed + 17)
        sel = np.sort(rng.choice(np.asarray(idx), min(self.dec_seqs, len(idx)), replace=False))
        F, Mv, Sv, Zx, Zy = [], [], [], [], []
        for s in sel:
            x = np.asarray(X[s], np.float32)
            ev = hft2.event_mask(x, hft2.I0_COLS)[1:]
            dk0, dk1 = hft2.move_labels(Y[s])
            F.append(hft2.decoder_inputs(x[1:][ev], x[:-1][ev], hft2.I0_COLS))
            Mv.append((dk1 - dk0)[ev]); Sv.append((dk0 + dk1)[ev])
            Zx.append(x[:-1][ev]); Zy.append(((dk1 - dk0) / 2)[ev])
        F, Mv, Sv = np.concatenate(F), np.concatenate(Mv), np.concatenate(Sv)
        dev = self.phi.device
        dec = self.decoder
        dec.set_norm(F.mean(0), F.std(0) + 1e-3)
        xf = torch.from_numpy(F).to(dev)
        ym = torch.from_numpy(np.clip(Mv, -hft2.MOVE_K, hft2.MOVE_K).astype(np.int64) + hft2.MOVE_K).to(dev)
        ys = torch.from_numpy(np.clip(Sv, -hft2.SPREAD_K, hft2.SPREAD_K).astype(np.int64) + hft2.SPREAD_K).to(dev)
        g = torch.Generator(device="cpu").manual_seed(seed + 17)
        opt = torch.optim.AdamW(dec.parameters(), lr=2e-3, weight_decay=1e-4)
        ce = nn.functional.cross_entropy
        for ep in range(self.dec_epochs):
            perm = torch.randperm(len(xf), generator=g).to(dev)
            tot = 0.0
            for i in range(0, len(perm), 4096):
                b = perm[i:i + 4096]
                lm, ls = dec(xf[b])
                loss = ce(lm, ym[b]) + ce(ls, ys[b])
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(b)
            for gr in opt.param_groups:
                gr["lr"] *= 0.6
            log({"decoder_epoch": ep, "loss": tot / len(xf)})
        for p in dec.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            em = dec.expected(xf)[0].cpu().numpy()
            max_logit = max(float(t.max()) for t in dec(xf[:200000]))
        lab = Mv != 0
        k["decoder"] = {"n_events": int(len(F)), "n_seqs": int(len(sel)),
                        "train_sign_acc": float(np.mean(np.sign(em[lab]) == np.sign(Mv[lab]))), "max_logit": max_logit,
                        "s": time.time() - t0}
        # imbalance proxy: ridge (float64) of the next true i0 move on x at the row before the event
        Zx, Zy = np.concatenate(Zx).astype(np.float64), np.concatenate(Zy).astype(np.float64)
        mu = Zx.mean(0)
        A = Zx - mu
        w = np.linalg.solve(A.T @ A + 1e-2 * len(A) * np.eye(NF), A.T @ (Zy - Zy.mean()))
        self.zw.copy_(torch.from_numpy(w.astype(np.float32)).to(dev))
        self.zb.copy_(torch.tensor(float(Zy.mean() - mu @ w), dtype=torch.float32, device=dev))
        zp = A @ w
        k["zproxy_corr"] = float(np.corrcoef(zp, Zy)[0, 1])
        log({"decoder": k["decoder"], "zproxy_corr": k["zproxy_corr"]})
        return k

    # ---------------------------------------------------------------- forward
    def path_features(self, x):
        """x (B, T, 112) full sequences -> (B, T, N_PATH)."""
        B, T, _ = x.shape
        prev = torch.cat([x[:, :1], x[:, :-1]], 1)
        out = []
        with torch.no_grad():
            for cols in (self.i0c, self.i1c):
                cols = cols.to(x.device)
                a, b = x[..., cols], prev[..., cols]
                ev = (a[..., :22] != b[..., :22]).any(-1)
                ev[:, 0] = False
                m = torch.zeros(B, T, device=x.device)
                s = torch.zeros(B, T, device=x.device)
                ae, be = a[ev], b[ev]
                me, se = self.decoder.expected(torch.cat([ae, be, ae - be], -1))
                m[ev], s[ev] = me, se
                out.append((m / 2, s, ev))
            zt = x @ self.zw + self.zb
            (m0, s0, ev0), (m1, _, ev1) = out
            return hft2.path_features_torch(m0, s0, ev0, m1, ev1, zt)

    def forward(self, x, state=None):
        assert state is None, "gru_hft2 forward supports full sequences only"
        state = self.init_state(x.shape[0], x.device)
        L = self.layers
        h, prev, seen = state[:L], state[L], state[L + 1]
        inp, _, _ = self.features(x, prev, seen)
        inp = torch.cat([inp, self.path_features(x)], -1)
        pred, new_h = self.gru(inp, h)
        return pred, [*new_h, x[:, -1:], torch.ones_like(seen)]


class StepWrapper(InnovStep):
    """ONNX export: only the GRU core (input = the assembled 240-vector); the front-end (innovations, bits,
    decoder, path engine) runs in numpy in src/solution_hft2.py."""

    def example_inputs(self):
        return (torch.zeros(1, 1, 2 * NF + len(EVENT_GROUPS) + hft2.N_PATH), *self.model.gru.init_state(1, "cpu"))

    def solution_files(self):
        m = self.model
        k = {n: getattr(m, n).detach().cpu().tolist() for n in ("phi", "c", "inv_sigma")}
        k.update(event_groups=[list(g) for g in EVENT_GROUPS], e_clip=5.0)
        k["dec"] = fold_decoder(m.decoder)
        k["zw"] = m.zw.detach().cpu().tolist()
        k["zb"] = float(m.zb)
        return "solution_hft2.py", {"input_constants.json": json.dumps(k), "hft2_engine.py": _engine_source()}


def fold_decoder(d):
    """Fold normalisation, column selection, the [a, b, a-b] layout and the biases into dense matrices on
    the buffer [x (112) | prev (112) | 1]: h1 = relu(W1 @ buf), h2 = relu(W2 @ [h1, 1]), o = W3 @ [h2, 1];
    r = R @ exp(o) gives (sum p*move, sum p, sum q*spread, sum q) of the two softmax heads."""
    dd = lambda t: t.detach().cpu().double()  # noqa: E731
    W = dd(d.net[0].weight) * dd(d.inv_std)[None]
    b1 = dd(d.net[0].bias) - W @ dd(d.mean)
    n = hft2.NZ
    Wa, Wb, Wc = W[:, :n], W[:, n:2 * n], W[:, 2 * n:]
    out = {}
    for name, cols in (("W1_i0", hft2.I0_COLS), ("W1_i1", hft2.I1_COLS)):
        F = torch.zeros(W.shape[0], 2 * NF + 1, dtype=torch.float64)
        F[:, cols] = Wa + Wc
        F[:, NF + cols] = Wb - Wc
        F[:, -1] = b1
        out[name] = F.float().tolist()
    out["W2"] = torch.cat([dd(d.net[2].weight), dd(d.net[2].bias)[:, None]], 1).float().tolist()
    out["W3"] = torch.cat([dd(d.head.weight), dd(d.head.bias)[:, None]], 1).float().tolist()
    nm, ns = 2 * hft2.MOVE_K + 1, 2 * hft2.SPREAD_K + 1
    R = torch.zeros(4, nm + ns, dtype=torch.float64)
    R[0, :nm] = torch.arange(-hft2.MOVE_K, hft2.MOVE_K + 1)
    R[1, :nm] = 1
    R[2, nm:] = torch.arange(-hft2.SPREAD_K, hft2.SPREAD_K + 1)
    R[3, nm:] = 1
    out["R"] = R.float().tolist()
    return out


def _engine_source():
    from pathlib import Path
    return Path(hft2.__file__).with_name("hft2_engine.py").read_text()


def build(cfg):
    return HftGRU(hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 2),
                  dec_seqs=cfg.get("dec_seqs", 500), dec_epochs=cfg.get("dec_epochs", 4))
