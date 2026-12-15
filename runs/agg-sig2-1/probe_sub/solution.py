"""sig-2 solution (copied to submission/solution.py for the gru_event model).

Row by row, causally (definitions in src/models/gru_event.py):
- event = the i0 price bytes (columns 0-21) differ from the previous row, or the row is the first of
  a sequence; i1 price / i0 trade / i1 trade change bits are bytes comparisons too.
- integrate-and-dump: counts and the i0 trade-volume sum accumulate on every row; on an event row the
  76-dim dump is formed, slow.onnx updates the 64-dim slow state, and the accumulators reset.
- model.onnx (fast 2x128 GRU) runs on every row with [x | slow state] (the slow state is forward
  filled: it only changes on event rows).
All state is reset whenever seq_ix changes.
"""
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import onnxruntime as ort

NF, N_DUMP = 112, 76
F32 = np.float32


def _session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.use_per_session_threads = True
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class PredictionModel:
    def __init__(self):
        here = Path(__file__).resolve().parent
        self.fast = _session(here / "model.onnx")
        self.slow = _session(here / "slow.onnx")
        ins = self.fast.get_inputs()
        self.state_names = [i.name for i in ins if i.name != "features"]
        self.states = [np.zeros(tuple(i.shape), dtype=F32) for i in ins if i.name != "features"]
        self.H = int(self.slow.get_inputs()[1].shape[-1])
        self.inp = np.zeros((1, 1, NF + self.H), dtype=F32)   # fast input [x | h_slow]
        self.fv = self.inp.reshape(-1)
        self.slow_in = np.zeros((1, 1, NF + N_DUMP), dtype=F32)
        self.sv = self.slow_in.reshape(-1)
        self.d = self.sv[NF:]
        self.h_slow = np.zeros((1, 1, self.H), dtype=F32)
        self.xe = np.zeros(NF, dtype=F32)                       # row of the previous event
        self.acc = np.zeros(4, dtype=np.float64)                # i0 dv sum over trade rows
        self.seq_ix = None
        self.pb = b""

    def _reset(self):
        for s in self.states:
            s.fill(0.0)
        self.h_slow.fill(0.0)
        self.t, self.te = 0, 0
        self.n1 = self.ntr = self.ntr1 = 0
        self.acc.fill(0.0)

    def _event(self, x, first):
        sv, d = self.sv, self.d
        sv[:NF] = x
        if first:
            d.fill(0.0)
        else:
            xe = self.xe
            xp = np.frombuffer(self.pb, dtype=F32)
            L = self.t - self.te
            d[0] = math.log1p(L)
            d[1] = math.log1p(self.n1)
            d[2] = math.log1p(self.ntr)
            d[3] = math.log1p(self.ntr1)
            d[4:8] = self.acc / max(self.ntr, 1)
            np.subtract(x[106:108], xe[106:108], out=d[8:10])
            np.subtract(xp[22:44], xe[22:44], out=d[10:32])
            np.subtract(x[22:44], xp[22:44], out=d[32:54])
            np.divide(d[10:32], F32(L), out=d[54:76])
        self.h_slow = self.slow.run(None, {"slow_in": self.slow_in, "h_slow": self.h_slow})[0]
        self.fv[NF:] = self.h_slow.reshape(-1)
        self.xe[:] = x
        self.te = self.t
        self.n1 = self.ntr = self.ntr1 = 0
        self.acc.fill(0.0)

    def predict(self, data_point):
        x = np.asarray(data_point.state, dtype=F32).reshape(NF)
        xb = x.tobytes()
        if data_point.seq_ix != self.seq_ix:  # new sequence: reset every state; row 0 is an event
            self.seq_ix = data_point.seq_ix
            self._reset()
            self._event(x, True)
        else:
            self.t += 1
            pb = self.pb
            if xb[208:296] != pb[208:296]:
                self.n1 += 1
            if xb[192:208] != pb[192:208]:
                self.ntr += 1
                self.acc += x[48:52]
            if xb[400:416] != pb[400:416]:
                self.ntr1 += 1
            if xb[:88] != pb[:88]:
                self._event(x, False)
        self.pb = xb
        self.fv[:NF] = x
        feed = {"features": self.inp}
        feed.update(zip(self.state_names, self.states))
        out = self.fast.run(None, feed)
        self.states = out[1:]
        if not data_point.need_prediction:
            return None
        return np.asarray(out[0], dtype=F32).reshape(2)
