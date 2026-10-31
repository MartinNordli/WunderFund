"""gru_innov_be solution (e-1 BatchEnsemble), copied to submission/solution.py.

Front-end exactly as the parent's fast path (src/solution_innov_fast.py): per row, causally,
e = clip(x*a - prev*b - d, -e_clip, e_clip) and one event bit per contiguous cell of event_span; both 0 on
the first row of each sequence. The resulting F-vector f (two copies alternate by row parity, so the previous
row's x is read from the other copy) is written as f * s1 (s1: [K, F] per-member input scales) into the
[1, K, F + K] input buffer with one broadcast multiply; the last K columns of the buffer hold a constant
identity (per-member gate bias). model.onnx: GRU(K) -> Mul -> GRU(K) -> Reshape -> Gemm (mean of the K heads).
Hidden states ping-pong between two buffer sets with one IOBinding each. All state resets when seq_ix changes.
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
        K = int(k["be_k"])
        F = 2 * NF + nb
        self.s1 = np.ascontiguousarray(np.asarray(k["s1"], dtype=np.float32).reshape(K, F))

        ins = self.session.get_inputs()
        states = [i for i in ins if i.name != "features"]
        self.buf = np.zeros((1, K, F + K), dtype=np.float32)
        self.buf[0, :, F:] = np.eye(K, dtype=np.float32)
        self.scaled = self.buf[0, :, :F]  # strided view written by one broadcast multiply per row
        self.f = [np.zeros(F, dtype=np.float32) for _ in range(2)]
        self.h = [[np.zeros(tuple(s.shape), dtype=np.float32) for s in states] for _ in range(2)]
        self.pred = np.zeros((1, 2), dtype=np.float32)
        self.pred2 = self.pred.reshape(2)
        self.xs = [f[:NF] for f in self.f]
        self.xe = [f[s0:s1] for f in self.f]
        self.e = [f[NF:2 * NF] for f in self.f]
        self.tail = [f[NF:] for f in self.f]
        self.bits = [f[2 * NF:] for f in self.f]
        self.t = np.zeros(NF, dtype=np.float32)
        self.ne = np.zeros(s1 - s0, dtype=bool)
        self.rb = np.zeros(nb, dtype=bool)
        feat_ov = ort.OrtValue.ortvalue_from_numpy(self.buf)
        self._keep, self.io = [feat_ov], []
        for p in range(2):
            io = self.session.io_binding()
            io.bind_ortvalue_input("features", feat_ov)
            for name, arr in zip([s.name for s in states], self.h[p]):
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
        if data_point.seq_ix != self.seq_ix:  # new sequence: reset every state, no innovation/event
            self.seq_ix = data_point.seq_ix
            for s in self.h[p]:
                s.fill(0.0)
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
            np.logical_or.reduceat(self.ne, self.starts, out=self.rb)
            np.copyto(self.bits[p], self.rb)
        np.multiply(self.f[p], self.s1, out=self.scaled)
        self.run(self.io[p])
        if not data_point.need_prediction:
            return None
        return self.pred2.copy()
