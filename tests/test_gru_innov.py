"""sig-4 checks: torch front-end == numpy reference; chunked forward == full forward; exported
submission (numpy front-end + ONNX core, row by row, 2 sequences => reset) == torch. Run: python tests/test_gru_innov.py"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from src.data import load_split  # noqa: E402
from src.features import innovations_np  # noqa: E402
from src.models import gru_innov  # noqa: E402


def main():
    X = load_split("train")["X"]
    check(X, {"hidden": 32, "layers": 2})
    check(X, {"hidden": 32, "layers": 2, "proj_rank": 16})  # tuned-lr112-1: low-rank input projection
    print("ALL OK")


def check(X, cfg):
    print("cfg", cfg)
    torch.manual_seed(0)
    m = gru_innov.build(cfg).eval()
    k = m.fit_constants(X, np.arange(40), seed=0)
    T = 400
    xs = [np.asarray(X[i, :T], dtype=np.float32) for i in (5, 7)]
    with torch.no_grad():
        # 1) front-end vs numpy reference
        st = m.init_state(1, "cpu")
        f, _, _ = m.features(torch.from_numpy(xs[0])[None], st[2], st[3])
        ref = innovations_np(xs[0], k["phi"], k["c"], k["sigma"])
        d1 = float(np.abs(f[0, :, 112:].numpy() - ref).max())
        print("frontend max diff", d1, "bit rates", ref[:, -3:].mean(0))
        assert d1 < 1e-4
        # 2) full-seq torch forward with explicit state carry == one pass (state handoff is causal)
        full, _ = m(torch.from_numpy(xs[0])[None])
        p1, st = m(torch.from_numpy(xs[0][:150])[None])
        p2, _ = m(torch.from_numpy(xs[0][150:])[None], st)
        worst = float((torch.cat([p1, p2], 1) - full).abs().max())
        print("chunked vs full max diff", worst)
        assert worst < 1e-4
    # 3) ONNX via the submission template
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        print("onnxruntime missing; skipped ONNX check")
        return
    from src.export import export_submission
    with tempfile.TemporaryDirectory() as d:
        export_submission(m, {"model": "gru_innov"}, d)
        import importlib.util
        spec = importlib.util.spec_from_file_location(f"solution_{len(cfg)}", os.path.join(d, "solution.py"))
        solution = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(solution)
        pm = solution.PredictionModel()
        import onnx
        print("graph ops", [n.op_type for n in onnx.load(os.path.join(d, "model.onnx")).graph.node])

        class DP:
            pass
        worst = 0.0
        for si, x in enumerate(xs):
            with torch.no_grad():
                full, _ = m(torch.from_numpy(x)[None])
            for t in range(T):
                dp = DP(); dp.seq_ix, dp.step_in_seq, dp.need_prediction, dp.state = si, t, t >= 99, x[t]
                p = pm.predict(dp)
                if p is not None:
                    worst = max(worst, float(np.abs(p - full[0, t].numpy()).max()))
        print("onnx vs torch max diff", worst)
        assert worst < 1e-4


if __name__ == "__main__":
    main()
