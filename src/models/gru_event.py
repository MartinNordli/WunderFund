"""sig-2: dual-clock recurrence with integrate-and-dump between i0 price events.

Fast (step-clock) path: the parent's 2x128 GRU, run on every row; its layer-1 input is
[x_t (112) | h_slow(t) (64)] = 176, where h_slow(t) is the slow state after the last event <= t
(forward fill).

Slow (event-clock) path: a 1x64 GRU that updates only on event rows. An event is a row whose i0
price vector (columns 0-21) differs bitwise from the previous row; row 0 of every sequence is an
event. (Bitwise and float `!=` agree on this data: no NaN and no -0.0 in the price columns. The
bitwise form makes the numpy inference test a plain bytes comparison.) i1 price changes are not
events: the target is piecewise constant on i0 price epochs (I-9), so the slow clock is the
target's own clock. i1 activity enters as a count in the dump instead.

On an event row s with previous event e (e < s) the slow cell reads [x_s | dump_s] = 112 + 76:
  0       log1p(s - e)                    epoch length in steps
  1       log1p(# i1 price-change rows)   in rows e+1..s
  2       log1p(# i0 trade rows)          rows where i0_dv0-3 (48-51) changed
  3       log1p(# i1 trade rows)          rows where i1_dv0-3 (100-103) changed
  4-7     mean of i0_dv0-3 over i0 trade rows in e+1..s (0 if none): trade-volume integral / count
  8-9     a2, a3 change: x_s - x_e
  10-31   net i0 book-volume flow at the old prices: x_{s-1} - x_e on i0_v0-21 (sum of the
          within-epoch volume deltas)
  32-53   last volume delta: x_s - x_{s-1} on i0_v0-21 (the jump at the event)
  54-75   mean within-epoch volume delta: (x_{s-1} - x_e) / (s - e)
Row 0: dump = 0. Change bits on row 0 are 0, so all counts and sums cover rows e+1..s exactly.

Training (whole sequences only): gather event rows per sequence into a padded compressed sequence,
run the slow GRU with cuDNN, scatter back with a forward fill (gather by cumsum(event) - 1). This is
the same function as the row-by-row inference in src/solution_event.py.
"""
import torch
from torch import nn

from .gru import StackedGRU

NF = 112
N_DUMP = 76
I0P, I1P, I0DV, I1DV, I0V, A23 = (0, 22), (52, 74), (48, 52), (100, 104), (22, 44), (106, 108)


def _changed(xi, a, b):
    """(B,T) bool: bitwise change of columns a:b vs the previous row; False on row 0."""
    c = (xi[:, 1:, a:b] != xi[:, :-1, a:b]).any(-1)
    return torch.cat([torch.zeros_like(c[:, :1]), c], 1)


def _take(x, pos):
    """x (B,T,F), pos (B,E) -> (B,E,F)."""
    return torch.gather(x, 1, pos[..., None].expand(-1, -1, x.shape[-1]))


class EventGRU(nn.Module):
    family = "rnn_gru"

    def __init__(self, hidden=128, layers=2, slow_hidden=64):
        super().__init__()
        self.hidden, self.layers, self.slow_hidden = hidden, layers, slow_hidden
        self.slow = nn.GRU(NF + N_DUMP, slow_hidden, batch_first=True)
        self.fast = StackedGRU(n_in=NF + slow_hidden, hidden=hidden, layers=layers)

    def events(self, x):
        xi = x.contiguous().view(torch.int32)
        ev = _changed(xi, *I0P)
        ev[:, 0] = True
        q = torch.stack([_changed(xi, *I1P), _changed(xi, *I0DV), _changed(xi, *I1DV)], -1).double()
        q = torch.cat([q, q[..., 1:2] * x[..., I0DV[0]:I0DV[1]].double()], -1)  # (B,T,7)
        return ev, q

    def dump(self, x, ev, q):
        """Returns the slow input (B,E,188), the event slot of every row (B,T) and the event positions."""
        B, T, _ = x.shape
        cnt = ev.long().cumsum(1)
        E = int(cnt[:, -1].max())
        b, t = ev.nonzero(as_tuple=True)
        pos = torch.full((B, E), T - 1, dtype=torch.long, device=x.device)
        pos[b, cnt[b, t] - 1] = t
        prv = torch.cat([torch.zeros_like(pos[:, :1]), pos[:, :-1]], 1)  # previous event (0 for slot 0)
        xs, xp, xe = _take(x, pos), _take(x, (pos - 1).clamp_min(0)), _take(x, prv)
        C = q.cumsum(1)
        S = _take(C, pos) - _take(C, prv)  # sums over rows e+1..s (float64)
        L = (pos - prv).double()
        n = S[..., :3]
        dv_mean = S[..., 3:] / S[..., 1:2].clamp_min(1.0)
        a, b2 = I0V
        net = xp[..., a:b2] - xe[..., a:b2]
        last = xs[..., a:b2] - xp[..., a:b2]
        mean = net / (pos - prv).clamp_min(1).to(x.dtype)[..., None]
        d64 = torch.cat([torch.log1p(L)[..., None], torch.log1p(n), dv_mean], -1).to(x.dtype)
        d = torch.cat([d64, xs[..., A23[0]:A23[1]] - xe[..., A23[0]:A23[1]], net, last, mean], -1)
        return torch.cat([xs, d], -1), cnt - 1

    def forward(self, x, state=None):
        """x: (B, T, 112) whole sequences from row 0. Returns (pred (B,T,2), fast states)."""
        if state is not None:
            raise NotImplementedError("EventGRU runs on whole sequences only (the event clock starts at row 0)")
        ev, q = self.events(x)
        slow_in, slot = self.dump(x, ev, q)
        hs, _ = self.slow(slow_in)
        h_ff = _take(hs, slot)
        return self.fast(torch.cat([x, h_ff], -1))


class SlowStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.gru = model.slow

    def forward(self, slow_in, h):
        _, h = self.gru(slow_in, h)
        return h


class StepWrapper(nn.Module):
    """ONNX export: model.onnx = the fast 2x128 GRU core (input [x | h_slow] = 176, one row);
    slow.onnx = one step of the slow GRU cell (input [x | dump] = 188), run only on event rows.
    The event test, the accumulators and the forward fill run in numpy (src/solution_event.py)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features, *hidden):
        pred, new = self.model.fast(features, list(hidden))
        return (pred, *new)

    def example_inputs(self):
        return (torch.zeros(1, 1, NF + self.model.slow_hidden), *self.model.fast.init_state(1, "cpu"))

    def state_names(self):
        return [f"hidden_{i}" for i in range(self.model.layers)]

    def solution_files(self):
        return "solution_event.py", {}

    def export_extra(self, sub_dir):
        step = SlowStep(self.model)
        ex = (torch.zeros(1, 1, NF + N_DUMP), torch.zeros(1, 1, self.model.slow_hidden))
        torch.onnx.export(step, ex, str(sub_dir / "slow.onnx"), input_names=["slow_in", "h_slow"],
                          output_names=["next_h_slow"], opset_version=17, dynamo=False)


def build(cfg):
    return EventGRU(hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 2),
                    slow_hidden=cfg.get("slow_hidden", 64))
