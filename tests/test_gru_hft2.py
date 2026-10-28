"""hft-2 checks: (1) path_features_torch == row-by-row PathEngine on random event streams; (2) exported
submission (numpy front-end + decoder + engine + ONNX core, row by row, 2 sequences => reset) == torch forward.
Run: python tests/test_gru_hft2.py"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from src import hft2  # noqa: E402
from src.data import load_split  # noqa: E402
from src.models import gru_hft2  # noqa: E402


def check_engine():
    rng = np.random.default_rng(0)
    B, T = 3, 600
    ev0 = rng.random((B, T)) < 0.2
    ev1 = rng.random((B, T)) < 0.1
    ev0[:, 0] = ev1[:, 0] = False
    m0, s0, m1, zt = (rng.normal(size=(B, T)).astype(np.float32) for _ in range(4))
    tt = lambda a: torch.from_numpy(a)  # noqa: E731
    f = hft2.path_features_torch(tt(m0), tt(s0), tt(ev0), tt(m1), tt(ev1), tt(zt)).numpy()
    worst = 0.0
    for b in range(B):
        eng = hft2.PathEngine()
        for t in range(T):
            g = eng.step(bool(ev0[b, t]), float(m0[b, t]), float(s0[b, t]), bool(ev1[b, t]), float(m1[b, t]),
                         float(zt[b, t]))
            worst = max(worst, float(np.abs(g - f[b, t]).max()))
    print("engine vs torch max diff", worst)
    assert worst < 1e-5


def main():
    check_engine()
    torch.manual_seed(0)
    tr = load_split("train")
    X, Y = tr["X"], tr["y"]
    m = gru_hft2.build({"hidden": 32, "layers": 2, "dec_seqs": 30, "dec_epochs": 1})
    m.fit_constants(X, np.arange(40), Y=Y, seed=0)
    m.eval()
    T = 1500
    xs = [np.asarray(X[i, :T], dtype=np.float32) for i in (5, 7)]
    with torch.no_grad():
        pf = m.path_features(torch.from_numpy(xs[0])[None])[0].numpy()
    print("path feature std", dict(zip(hft2.PATH_FEATURE_NAMES, np.round(pf.std(0), 3))))
    from src.export import export_submission
    with tempfile.TemporaryDirectory() as d:
        export_submission(m, {"model": "gru_hft2"}, d)
        sys.path.insert(0, d)
        import solution
        pm = solution.PredictionModel()

        class DP:
            pass
        worst, worst_f = 0.0, 0.0
        for si, x in enumerate(xs):
            with torch.no_grad():
                full, _ = m(torch.from_numpy(x)[None])
                pfx = m.path_features(torch.from_numpy(x)[None])[0].numpy()
            for t in range(T):
                dp = DP(); dp.seq_ix, dp.step_in_seq, dp.need_prediction, dp.state = si, t, t >= 99, x[t]
                p = pm.predict(dp)
                worst_f = max(worst_f, float(np.abs(pm.v[pm.nb:] - pfx[t]).max()))
                if p is not None:
                    worst = max(worst, float(np.abs(p - full[0, t].numpy()).max()))
        print("path features solution vs torch max diff", worst_f)
        print("onnx vs torch max diff", worst)
        assert worst_f < 1e-4 and worst < 1e-4
    print("ALL OK")


if __name__ == "__main__":
    main()
