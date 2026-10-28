"""hft-2 solution (copied to submission/solution.py for the gru_hft2 model).

Per row, causally (state reset whenever seq_ix changes):
  - parent front-end: e = clip((x - phi*prev - c) * inv_sigma, -5, 5) and 3 event bits (i0 price, i1 price,
    i0 trade group changed vs the previous row); 0 on the first row of a sequence;
  - move decoder (numpy MLP, normalisation folded into W1) on rows s-1, s, run only on rows where the i0 or i1
    price vector changed: decoded move = E[move class]/2 and spread change = E[spread class];
  - event-time path engine (hft2_engine.py, the row-by-row reference of the training front-end) -> 13 features.
The 240-vector [x | e | bits | path] goes into model.onnx (2x128 GRU core) with its hidden states.
"""
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import onnxruntime as ort

NF = 112
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("hft2_engine", HERE / "hft2_engine.py")
hft2_engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hft2_engine)


class _Decoder:
    """Folded MLP (see gru_hft2.fold_decoder): buf = [x | prev | 1] is filled by the caller."""

    def __init__(self, d):
        f = lambda k: np.ascontiguousarray(np.asarray(d[k], dtype=np.float32))  # noqa: E731
        self.W1 = {0: f("W1_i0"), 1: f("W1_i1")}
        self.W2, self.W3, self.R = f("W2"), f("W3"), f("R")
        self.h1 = np.ones(self.W2.shape[1], np.float32)  # trailing 1 = bias input
        self.h2 = np.ones(self.W3.shape[1], np.float32)
        self.h1v, self.h2v = self.h1[:-1], self.h2[:-1]
        self.o = np.zeros(self.W3.shape[0], np.float32)
        self.r = np.zeros(4, np.float32)
        self.cap = np.float32(80.0)

    def __call__(self, inst, buf):
        """-> [sum p*move, sum p, sum q*spread, sum q] (python floats)."""
        h1v, h2v, o = self.h1v, self.h2v, self.o
        np.matmul(self.W1[inst], buf, out=h1v)
        np.maximum(h1v, 0, out=h1v)
        np.matmul(self.W2, self.h1, out=h2v)
        np.maximum(h2v, 0, out=h2v)
        np.matmul(self.W3, self.h2, out=o)
        np.minimum(o, self.cap, out=o)
        np.exp(o, out=o)
        return np.matmul(self.R, o, out=self.r).tolist()


class PredictionModel:
    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.use_per_session_threads = True
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(HERE / "model.onnx"), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        ins = self.session.get_inputs()
        self.state_names = [i.name for i in ins if i.name != "features"]
        self.states = [np.zeros(tuple(i.shape), dtype=np.float32) for i in ins if i.name != "features"]
        k = json.loads((HERE / "input_constants.json").read_text())
        self.phi = np.asarray(k["phi"], dtype=np.float32)
        self.c = np.asarray(k["c"], dtype=np.float32)
        self.inv_sigma = np.asarray(k["inv_sigma"], dtype=np.float32)
        self.lo, self.hi = np.float32(-k["e_clip"]), np.float32(k["e_clip"])
        self.groups = [tuple(g) for g in k["event_groups"]]
        assert self.groups == [(0, 22), (52, 74), (44, 52)]  # unrolled in predict()
        self.dec = _Decoder(k["dec"])
        self.zw = np.asarray(k["zw"], dtype=np.float32)
        self.zb = np.float32(k["zb"])
        self.buf = np.ones(2 * NF + 1, dtype=np.float32)  # [x | prev | 1] for the decoder (event rows only)
        nb = 2 * NF + len(self.groups)
        self.nb = nb
        self.inp = np.zeros((1, 1, nb + hft2_engine.N_PATH), dtype=np.float32)
        self.v = self.inp.reshape(-1)
        self.e = self.v[NF:2 * NF]
        self.engine = hft2_engine.PathEngine()
        self.engine.out = self.v[nb:nb + 11]
        self.prev = np.zeros(NF, dtype=np.float32)
        self.tmp = np.zeros(NF, dtype=np.float32)
        self.seq_ix = None

    def predict(self, data_point):
        x = np.asarray(data_point.state, dtype=np.float32).reshape(NF)
        v, prev, nb, eng = self.v, self.prev, self.nb, self.engine
        zt = float(np.dot(self.zw, x)) + float(self.zb)
        if data_point.seq_ix != self.seq_ix:  # new sequence: reset every state, no innovation/event
            self.seq_ix = data_point.seq_ix
            for s in self.states:
                s.fill(0.0)
            v[NF:] = 0.0
            eng.reset()
        else:
            t = self.tmp
            np.multiply(self.phi, prev, out=t)
            np.subtract(x, t, out=t)
            np.subtract(t, self.c, out=t)
            np.multiply(t, self.inv_sigma, out=t)
            np.maximum(t, self.lo, out=t)
            np.minimum(t, self.hi, out=self.e)
            ev0 = bool((x[0:22] != prev[0:22]).any())
            ev1 = bool((x[52:74] != prev[52:74]).any())
            ev2 = bool((x[44:52] != prev[44:52]).any())
            v[2 * NF] = 1.0 if ev0 else 0.0
            v[2 * NF + 1] = 1.0 if ev1 else 0.0
            v[2 * NF + 2] = 1.0 if ev2 else 0.0
            if ev0 or ev1:
                buf = self.buf
                buf[:NF] = x
                buf[NF:2 * NF] = prev
                m0 = s0 = m1 = 0.0
                if ev0:
                    a, b, c, d = self.dec(0, buf)
                    m0 = 0.5 * a / b
                    s0 = c / d
                if ev1:
                    a, b, _, _ = self.dec(1, buf)
                    m1 = 0.5 * a / b
                eng.step_event(ev0, m0, s0, ev1, m1)  # writes v[nb:nb + 11]
        v[nb + 11] = zt
        v[nb + 12] = eng.beta * zt
        eng.zprev = zt
        v[:NF] = x
        prev[:] = x
        feed = {"features": self.inp}
        feed.update(zip(self.state_names, self.states))
        out = self.session.run(None, feed)
        self.states = out[1:]
        if not data_point.need_prediction:
            return None
        return np.asarray(out[0], dtype=np.float32).reshape(2)
