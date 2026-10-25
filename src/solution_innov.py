"""sig-4 solution (copied to submission/solution.py for the gru_innov model).

Per row, causally: e = clip((x - phi*prev - c) * inv_sigma, -5, 5) and 3 event bits (any column of
the i0 price / i1 price / i0 trade group differs from the previous row); both are 0 on the first row
of each sequence. Constants (fitted on train only) come from input_constants.json. The vector
[x | e | bits] (227) goes into model.onnx (the 2x128 GRU core) with its hidden states. All state
(hidden + previous row) is reset whenever seq_ix changes.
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
        ins = self.session.get_inputs()
        self.state_names = [i.name for i in ins if i.name != "features"]
        self.states = [np.zeros(tuple(i.shape), dtype=np.float32) for i in ins if i.name != "features"]
        k = json.loads((here / "input_constants.json").read_text())
        self.phi = np.asarray(k["phi"], dtype=np.float32)
        self.c = np.asarray(k["c"], dtype=np.float32)
        self.inv_sigma = np.asarray(k["inv_sigma"], dtype=np.float32)
        self.lo, self.hi = np.float32(-k["e_clip"]), np.float32(k["e_clip"])
        self.groups = [tuple(g) for g in k["event_groups"]]
        nb = 2 * NF + len(self.groups)
        self.inp = np.zeros((1, 1, nb), dtype=np.float32)
        self.v = self.inp.reshape(nb)
        self.e = self.v[NF:2 * NF]
        self.prev = np.zeros(NF, dtype=np.float32)
        self.tmp = np.zeros(NF, dtype=np.float32)
        self.seq_ix = None

    def predict(self, data_point):
        x = np.asarray(data_point.state, dtype=np.float32).reshape(NF)
        v, prev = self.v, self.prev
        if data_point.seq_ix != self.seq_ix:  # new sequence: reset every state, no innovation/event
            self.seq_ix = data_point.seq_ix
            for s in self.states:
                s.fill(0.0)
            v[NF:] = 0.0
        else:
            t = self.tmp
            np.multiply(self.phi, prev, out=t)
            np.subtract(x, t, out=t)
            np.subtract(t, self.c, out=t)
            np.multiply(t, self.inv_sigma, out=t)
            np.maximum(t, self.lo, out=t)
            np.minimum(t, self.hi, out=self.e)
            for j, (a, b) in enumerate(self.groups):
                v[2 * NF + j] = 1.0 if (x[a:b] != prev[a:b]).any() else 0.0
        v[:NF] = x
        prev[:] = x
        feed = {"features": self.inp}
        feed.update(zip(self.state_names, self.states))
        out = self.session.run(None, feed)
        self.states = out[1:]
        if not data_point.need_prediction:
            return None
        return np.asarray(out[0], dtype=np.float32).reshape(2)
