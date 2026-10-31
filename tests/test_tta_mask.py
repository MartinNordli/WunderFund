"""e-5 checks: the batch-K ONNX submission (numpy masks + ReduceMean) equals the torch mean of the K
masked passes. Run (train image): python tests/test_tta_mask.py <parent_run_dir> <out_dir> [members]"""
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from src import tta_mask  # noqa: E402
from src.data import load_split  # noqa: E402


def main():
    parent, out = Path(sys.argv[1]), Path(sys.argv[2])
    members = sys.argv[3].split(",") if len(sys.argv) > 3 else ["none", "i1vol", "part20_0_s0", "part20_1_s0"]
    torch.set_num_threads(1)
    # mask sanity
    for m in members:
        k = tta_mask.member_mask(m)
        assert k.shape == (tta_mask.N_IN,) and np.all(k[-3:] == 1), m
        print(m, "dropped cols", int((k == 0).sum()))
    a = tta_mask.member_mask("part20_0_s0") * 0 + 1
    for j in range(4):  # part chunks are disjoint
        a -= 1 - tta_mask.member_mask(f"part20_{j}_s0")
    assert a.min() >= 0
    tta_mask.stage_export({}, out, parent, members, print)
    sub = out / "submission"
    spec = importlib.util.spec_from_file_location("sol", sub / "solution.py")
    sol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sol)
    X = load_split("search")["X"]
    T = 600
    ref = tta_mask.predict_members(tta_mask.load_parent(parent)[0], X[:, :T], [0, 1],
                                   [tta_mask.member_mask(m) for m in members], log=lambda s: None).mean(0)
    pm = sol.PredictionModel()
    got = np.zeros((2, T, 2), np.float32)
    for s in range(2):
        for t in range(T):
            dp = types.SimpleNamespace(seq_ix=s, step_in_seq=t, need_prediction=t >= 99, state=np.asarray(X[s, t]))
            r = pm.predict(dp)
            if r is not None:
                got[s, t] = r
    d = float(np.abs(got[:, 99:] - ref[:, 99:]).max())
    print("parity max abs diff onnx K vs torch mean", d)
    assert d < 1e-4, d
    (out / "logs").mkdir(exist_ok=True)
    (out / "logs" / "test_tta_mask.json").write_text(json.dumps({"members": members, "parity_max_abs": d}))
    print("ok")


if __name__ == "__main__":
    main()
