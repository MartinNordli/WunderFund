"""gru_innov solution, fast path (L-8, L-14).

Per row, causally: e = clip(x*a - prev*b - d, -5, 5) with a = inv_sigma, b = phi*inv_sigma, d = c*inv_sigma
(the AR(1) innovation, constants folded), and 4 event bits = any change vs the previous row in the
contiguous column groups [0:22, 22:44, 44:52, 52:74] (the 22:44 bit has zero weight in the graph).
Both are 0 on the first row of each sequence. model.onnx is a 4-node core (GRU, GRU, MatMul, Add).
Two input/state buffers alternate by row parity, each with its own IOBinding: the previous row's x is
read from the other buffer, and the GRU writes its next hidden states straight into the other buffer's
state arrays, so no per-row copies or feed dicts are needed.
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
NB = 4
GROUP_STARTS = np.array([0, 22, 44, 52], dtype=np.intp)
NE = 74  # columns covered by the event groups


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
        nh = self.session.get_inputs()[1].shape[-1]

        self.inp = [np.zeros((1, 1, 2 * NF + NB), dtype=np.float32) for _ in range(2)]
        self.h0 = [np.zeros((1, 1, nh), dtype=np.float32) for _ in range(2)]
        self.h1 = [np.zeros((1, 1, nh), dtype=np.float32) for _ in range(2)]
        self.pred = np.zeros((1, 1, 2), dtype=np.float32)
        self.pred2 = self.pred.reshape(2)
        flat = [b.reshape(-1) for b in self.inp]
        self.xs = [f[:NF] for f in flat]
        self.xe = [f[:NE] for f in flat]
        self.e = [f[NF:2 * NF] for f in flat]
        self.tail = [f[NF:] for f in flat]
        self.bits = [f[2 * NF:] for f in flat]
        self.t = np.zeros(NF, dtype=np.float32)
        self.ne = np.zeros(NE, dtype=bool)
        self.rb = np.zeros(NB, dtype=bool)
        self._keep = []
        self.io = []
        for p in range(2):
            io = self.session.io_binding()
            for name, arr in (("features", self.inp[p]), ("hidden_0", self.h0[p]), ("hidden_1", self.h1[p])):
                ov = ort.OrtValue.ortvalue_from_numpy(arr)
                self._keep.append(ov)
                io.bind_ortvalue_input(name, ov)
            for name, arr in (("next_hidden_0", self.h0[1 - p]), ("next_hidden_1", self.h1[1 - p]),
                              ("prediction", self.pred)):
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
        if data_point.seq_ix != self.seq_ix:  # new sequence: reset every state, no innovation/event
            self.seq_ix = data_point.seq_ix
            self.h0[p].fill(0.0)
            self.h1[p].fill(0.0)
            self.tail[p].fill(0.0)
        else:
            q = 1 - p
            e, t = self.e[p], self.t
            np.multiply(xs, self.a, out=e)
            np.multiply(self.xs[q], self.b, out=t)
            np.subtract(e, t, out=e)
            np.subtract(e, self.d, out=e)
            np.maximum(e, self.lo, out=e)
            np.minimum(e, self.hi, out=e)
            np.not_equal(self.xe[p], self.xe[q], out=self.ne)
            np.logical_or.reduceat(self.ne, GROUP_STARTS, out=self.rb)
            np.copyto(self.bits[p], self.rb)
        self.run(self.io[p])
        if not data_point.need_prediction:
            return None
        return self.pred2.copy()
