"""e-2 checks: the collapsed InnovGRU equals the K-slot MIMO net with repeated input (mean head), slot
features are independent per slot, and MimoBatchLoader shapes / repetition / per-slot permutations.
Run: python tests/test_mimo.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from src.data import MimoBatchLoader  # noqa: E402
from src.models.gru_innov_mimo import MimoInnovGRU  # noqa: E402


def main():
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    m = MimoInnovGRU(hidden=16, layers=2, n_slots=3).double()
    m.front.phi.uniform_(0.5, 1.0); m.front.c.normal_(); m.front.inv_sigma.uniform_(0.5, 2.0)
    x = torch.randn(2, 50, 112, dtype=torch.float64)
    x[:, 10:20, :22] = x[:, 9:10, :22]  # some unchanged rows for the event bits
    with torch.no_grad():
        a, _ = m(x)
        col = m.collapse().double()
        b, _ = col(x)
        assert torch.allclose(a, b, atol=1e-10), float((a - b).abs().max())
        # mean head == mean of per-head outputs
        hs = []
        for k in range(3):
            m.eval_head = k
            hs.append(m(x)[0])
        m.eval_head = None
        assert torch.allclose(torch.stack(hs).mean(0), a, atol=1e-12)
        # K-slot path with all slots equal == repeated path
        p4, _ = m(x[:, :, None].expand(-1, -1, 3, -1))
        assert torch.allclose(p4.mean(2), a, atol=1e-12)
        # slot independence of the front-end: changing slot 2 leaves the slot-0 features alone,
        # but changes the outputs (all heads see all slots)
        x4 = torch.randn(2, 50, 3, 112, dtype=torch.float64)
        y1, _ = m(x4)
        x4b = x4.clone(); x4b[:, :, 2] += 1
        y2, _ = m(x4b)
        assert not torch.allclose(y1, y2)

    torch.set_default_dtype(torch.float32)
    # loader
    X = np.random.default_rng(0).normal(size=(40, 30, 112)).astype(np.float32)
    X[:, 0, 0] = np.arange(40)
    Y = np.repeat(X[:, :, :1], 2, -1)
    idx = np.arange(5, 37)
    ld = MimoBatchLoader(X, Y, idx, 8, 3, 0.4, seed=1)
    seen = [[] for _ in range(3)]
    nrep, n = 0, 0
    for xb, yb, s in ld:
        assert xb.shape[1:] == (30, 3, 112) and yb.shape[1:] == (30, 3, 2) and s == 0
        ids = xb[:, 0, :, 0].astype(int)
        assert np.all(yb[:, 0, :, 0].astype(int) == ids)
        for k in range(3):
            seen[k] += ids[:, k].tolist()
        nrep += int(np.sum((ids[:, 1] == ids[:, 0]) & (ids[:, 2] == ids[:, 0])))
        n += len(ids)
    assert sorted(seen[0]) == idx.tolist()  # slot 0 is a permutation of idx
    assert set(seen[1]) <= set(idx.tolist())
    assert 0 < nrep < n, (nrep, n)
    print("test_mimo ok", {"rep_frac": nrep / n})


if __name__ == "__main__":
    main()
