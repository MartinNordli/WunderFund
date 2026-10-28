"""sig-2 checks. Run: python tests/test_gru_event.py
1) torch slow input (events + integrate-and-dump) == a naive per-row python reference;
2) causality: predictions on rows < T do not change when later rows are appended;
3) batching/padding: a 2-sequence batch with different event counts == each sequence alone;
4) exported submission (numpy event clock + slow.onnx + model.onnx, row by row, 3 sequences in a row
   so the seq_ix reset is exercised) == batched torch forward."""
import math
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from src.data import load_split  # noqa: E402
from src.models import gru_event  # noqa: E402


def reference_slow_inputs(x):
    """Naive per-row integrate-and-dump. Returns (event rows, slow inputs (E, 188))."""
    rows, out = [], []
    e = 0
    for s in range(len(x)):
        if s > 0 and not np.array_equal(x[s, :22].view(np.int32), x[s - 1, :22].view(np.int32)):
            pass
        elif s > 0:
            continue
        d = np.zeros(76, np.float32)
        if s > 0:
            seg = range(e + 1, s + 1)
            ch = lambda r, a, b: not np.array_equal(x[r, a:b].view(np.int32), x[r - 1, a:b].view(np.int32))
            n1 = sum(ch(r, 52, 74) for r in seg)
            tr = [r for r in seg if ch(r, 48, 52)]
            n1t = sum(ch(r, 100, 104) for r in seg)
            dv = np.zeros(4) if not tr else x[tr, 48:52].astype(np.float64).sum(0) / len(tr)
            L = s - e
            d[0], d[1], d[2], d[3] = math.log1p(L), math.log1p(n1), math.log1p(len(tr)), math.log1p(n1t)
            d[4:8] = dv
            d[8:10] = x[s, 106:108] - x[e, 106:108]
            d[10:32] = x[s - 1, 22:44] - x[e, 22:44]
            d[32:54] = x[s, 22:44] - x[s - 1, 22:44]
            d[54:76] = d[10:32] / np.float32(L)
        rows.append(s)
        out.append(np.concatenate([x[s], d]))
        e = s
    return np.array(rows), np.stack(out)


def main():
    torch.manual_seed(0)
    X = load_split("train")["X"]
    T = 1500
    picks = (8, 7, 26)  # high / low / high i0 activity (train seqs; no labels used)
    xs = [np.ascontiguousarray(X[i, 2000:2000 + T], dtype=np.float32) for i in picks]
    m = gru_event.build({"hidden": 32, "layers": 2, "slow_hidden": 16}).eval()
    with torch.no_grad():
        # 1) dump vs reference
        for x in xs:
            xt = torch.from_numpy(x)[None]
            ev, q = m.events(xt)
            slow_in, slot = m.dump(xt, ev, q)
            rows, ref = reference_slow_inputs(x)
            assert np.array_equal(np.flatnonzero(ev[0].numpy()), rows)
            diff = float(np.abs(slow_in[0].numpy() - ref).max())
            print(f"events {len(rows)}/{T}  dump max diff {diff:.2e}  slot ok", bool((slot[0] >= 0).all()))
            assert diff < 1e-5
        # 2) causality
        full, _ = m(torch.from_numpy(xs[0])[None])
        part, _ = m(torch.from_numpy(xs[0][:700])[None])
        c = float((full[:, :700] - part).abs().max())
        print("causality max diff", c)
        assert c < 1e-5
        # 3) batch == single
        both, _ = m(torch.from_numpy(np.stack(xs[:2])))
        one, _ = m(torch.from_numpy(xs[1])[None])
        bd = max(float((both[0] - full[0]).abs().max()), float((both[1] - one[0]).abs().max()))
        print("batch vs single max diff", bd)
        assert bd < 1e-5
    # 4) ONNX row by row via the submission
    from src.export import export_submission
    with tempfile.TemporaryDirectory() as d:
        export_submission(m, {"model": "gru_event"}, d)
        sys.path.insert(0, d)
        import solution
        pm = solution.PredictionModel()

        class DP:
            pass
        worst = 0.0
        for si, x in enumerate(xs):
            with torch.no_grad():
                ref, _ = m(torch.from_numpy(x)[None])
            for t in range(T):
                dp = DP(); dp.seq_ix, dp.step_in_seq, dp.need_prediction, dp.state = 100 + si, t, t >= 99, x[t]
                p = pm.predict(dp)
                if p is not None:
                    worst = max(worst, float(np.abs(p - ref[0, t].numpy()).max()))
        print("onnx row-by-row vs torch max diff", worst)
        assert worst < 1e-4
    print("ALL OK")


if __name__ == "__main__":
    main()
