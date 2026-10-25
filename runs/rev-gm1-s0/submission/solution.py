"""Generic stateful ONNX solution (copied to runs/<id>/submission/solution.py by src/export.py).

model.onnx contract: input "features" (1, 1, 112) plus any number of state inputs; outputs
"prediction" (1, 1, 2) followed by the next states in the same order as the state inputs.
State inputs start at zero and are reset whenever seq_ix changes.
"""
from pathlib import Path
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import onnxruntime as ort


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
        self.session = ort.InferenceSession(str(Path(__file__).resolve().parent / "model.onnx"),
                                            sess_options=opts, providers=["CPUExecutionProvider"])
        ins = self.session.get_inputs()
        self.state_names = [i.name for i in ins if i.name != "features"]
        self.state_shapes = [tuple(i.shape) for i in ins if i.name != "features"]
        self.states = [np.zeros(s, dtype=np.float32) for s in self.state_shapes]
        self.seq_ix = None

    def predict(self, data_point):
        if data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            for s in self.states:
                s.fill(0.0)
        feed = {"features": np.asarray(data_point.state, dtype=np.float32).reshape(1, 1, -1)}
        feed.update(zip(self.state_names, self.states))
        out = self.session.run(None, feed)
        self.states = out[1:]
        if not data_point.need_prediction:
            return None
        return np.asarray(out[0], dtype=np.float32).reshape(2)
