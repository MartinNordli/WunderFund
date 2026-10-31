"""gru_innov solution, fast path (copied to submission/solution.py; L-8, L-14).

Per row, causally: e = clip(x*a - prev*b - d, -e_clip, e_clip) with a = inv_sigma, b = phi*inv_sigma,
d = c*inv_sigma (the AR(1) innovation with its constants folded), and one event bit per contiguous
column cell of event_span split at group_starts (any change vs the previous row; cells that are no
event group have zero weight in model.onnx). Both are 0 on the first row of each sequence.
Sentinel hygiene (d-6, if input_constants.json has sentinel_span): for the columns in sentinel_span
the bit s = (x <= sentinel_thr) is appended after the event bits (also on the first row), x is
replaced in place by the last non-sentinel value (0 before the first one; the innovation then uses
this filled row and the previous filled row), and e = 0 where s.
model.onnx is the lean core from src/fast_innov.py (GRU layers, MatMul, Add). Two input/state buffer
sets alternate by row parity, each with its own IOBinding: the previous row's x is read from the
other buffer and the GRUs write their next hidden states straight into the other buffer set, so there
are no per-row copies or feed dicts. All state is reset whenever seq_ix changes.
"""
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import onnxruntime as ort

NF = 112


class PredictionModel:
    def __init__(self):
        here = Path(__file__).resolve().parent
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.use_per_session_threads = True
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(here / "model.onnx"), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        k = json.loads((here / "input_constants.json").read_text())
        phi = np.asarray(k["phi"], dtype=np.float32)
        c = np.asarray(k["c"], dtype=np.float32)
        inv_sigma = np.asarray(k["inv_sigma"], dtype=np.float32)
        self.a, self.b, self.d = inv_sigma, phi * inv_sigma, c * inv_sigma
        self.lo, self.hi = np.float32(-k["e_clip"]), np.float32(k["e_clip"])
        s0, s1 = k["event_span"]
        self.starts = np.asarray(k["group_starts"], dtype=np.intp)
        nb = len(self.starts)
        sp = k.get("sentinel_span")
        self.sent = sp is not None
        lo, hi = sp if self.sent else (0, 0)
        ns = hi - lo
        self.thr = np.float32(k["sentinel_thr"]) if self.sent else None

        ins = self.session.get_inputs()
        states = [i for i in ins if i.name != "features"]
        self.inp = [np.zeros((1, 1, 2 * NF + nb + ns), dtype=np.float32) for _ in range(2)]
        self.h = [[np.zeros(tuple(s.shape), dtype=np.float32) for s in states] for _ in range(2)]
        self.pred = np.zeros((1, 1, 2), dtype=np.float32)
        self.pred2 = self.pred.reshape(2)
        flat = [b.reshape(-1) for b in self.inp]
        self.xs = [f[:NF] for f in flat]
        self.xe = [f[s0:s1] for f in flat]
        self.e = [f[NF:2 * NF] for f in flat]
        self.tail = [f[NF:] for f in flat]
        self.bits = [f[2 * NF:2 * NF + nb] for f in flat]
        self.xsent = [f[lo:hi] for f in flat]
        self.esent = [f[NF + lo:NF + hi] for f in flat]
        self.sbits = [f[2 * NF + nb:] for f in flat]
        self.sb = np.zeros(ns, dtype=bool)
        self.t = np.zeros(NF, dtype=np.float32)
        self.ne = np.zeros(s1 - s0, dtype=bool)
        self.rb = np.zeros(nb, dtype=bool)
        self._keep, self.io = [], []
        for p in range(2):
            io = self.session.io_binding()
            for name, arr in (("features", self.inp[p]), *zip([s.name for s in states], self.h[p])):
                ov = ort.OrtValue.ortvalue_from_numpy(arr)
                self._keep.append(ov)
                io.bind_ortvalue_input(name, ov)
            for name, arr in (("prediction", self.pred), *zip([f"next_{s.name}" for s in states], self.h[1 - p])):
                ov = ort.OrtValue.ortvalue_from_numpy(arr)
                self._keep.append(ov)
                io.bind_ortvalue_output(name, ov)
            self.io.append(io)
        self.run = self.session.run_with_iobinding
        self.p = 0
        self.seq_ix = None

    def predict(self, data_point):
        p = self.p = 1 - self.p
        xs = self.xs[p]
        np.copyto(xs, data_point.state)
        if self.sent:
            sb = self.sb
            np.less_equal(self.xsent[p], self.thr, out=sb)
        if data_point.seq_ix != self.seq_ix:  # new sequence: reset every state, no innovation/event
            self.seq_ix = data_point.seq_ix
            for s in self.h[p]:
                s.fill(0.0)
            self.tail[p].fill(0.0)
            if self.sent:
                np.copyto(self.xsent[p], 0.0, where=sb)
                np.copyto(self.sbits[p], sb)
        else:
            q = 1 - p
            if self.sent:
                np.copyto(self.xsent[p], self.xsent[q], where=sb)
            e, t = self.e[p], self.t
            np.multiply(xs, self.a, out=e)
            np.multiply(self.xs[q], self.b, out=t)
            np.subtract(e, t, out=e)
            np.subtract(e, self.d, out=e)
            np.maximum(e, self.lo, out=e)
            np.minimum(e, self.hi, out=e)
            np.not_equal(self.xe[p], self.xe[q], out=self.ne)
            np.logical_or.reduceat(self.ne, self.starts, out=self.rb)
            np.copyto(self.bits[p], self.rb)
            if self.sent:
                np.copyto(self.esent[p], 0.0, where=sb)
                np.copyto(self.sbits[p], sb)
        self.run(self.io[p])
        if not data_point.need_prediction:
            return None
        return self.pred2.copy()
