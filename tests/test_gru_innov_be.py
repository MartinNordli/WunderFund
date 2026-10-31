"""e-1 checks: BatchEnsemble forward == mean of members; members differ; chunked == full; member loss
== mean of per-member losses; exported submission (numpy front-end + hand-built ONNX, row by row,
2 sequences => reset) == torch. Run: python tests/test_gru_innov_be.py"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from src.data import load_split  # noqa: E402
from src.models import gru_innov_be  # noqa: E402
from src.train import loss_fn  # noqa: E402


def main():
    torch.manual_seed(0)
    X = load_split("train")["X"]
    y = load_split("train")["y"]
    m = gru_innov_be.build({"hidden": 32, "layers": 2, "be_k": 3}).eval()
    m.fit_constants(X, np.arange(40), seed=0)
    with torch.no_grad():  # make heads/biases clearly member-specific
        m.head_b.normal_(0, 0.1)
    T = 400
    xs = [np.asarray(X[i, :T], dtype=np.float32) for i in (5, 7)]
    with torch.no_grad():
        xb = torch.from_numpy(np.stack(xs))
        mem, _ = m.members(xb)
        mean, _ = m(xb)
        d = float((mem.mean(0) - mean).abs().max())
        spread = float((mem[0] - mem[1]).abs().mean())
        print("mean-of-members diff", d, "member spread", spread)
        assert d < 1e-6 and spread > 1e-3
        p1, st = m(xb[:, :150])
        p2, _ = m(xb[:, 150:], st)
        worst = float((torch.cat([p1, p2], 1) - mean).abs().max())
        print("chunked vs full max diff", worst)
        assert worst < 1e-4
        # member loss on the tiled batch == mean of per-member losses
        yb = torch.from_numpy(np.stack([np.asarray(y[i, :T]) for i in (5, 7)]))
        mask = (torch.arange(T) >= 99)[None].expand(2, -1)
        lt = sum(f * loss_fn(pred, yb.repeat(rep, 1, 1), mask.repeat(rep, 1), "wmse", 0.5)
                 for pred, rep, f in m.train_chunks(xb))
        m.chunk = 3
        (pa, ra, _), = list(m.train_chunks(xb))
        la = loss_fn(pa, yb.repeat(ra, 1, 1), mask.repeat(ra, 1), "wmse", 0.5)
        assert abs(la.item() - lt.item()) < 1e-5
        lm = np.mean([loss_fn(mem[k], yb, mask, "wmse", 0.5).item() for k in range(3)])
        print("tiled loss", lt.item(), "mean member loss", lm)
        assert abs(lt.item() - lm) < 1e-5
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        print("onnxruntime missing; skipped ONNX check")
        return
    from src.export import export_submission
    with tempfile.TemporaryDirectory() as dd:
        export_submission(m, {"model": "gru_innov_be"}, dd)
        sys.path.insert(0, dd)
        import solution
        pm = solution.PredictionModel()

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
    print("ALL OK")


if __name__ == "__main__":
    main()
