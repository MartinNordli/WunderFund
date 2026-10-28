"""Benchmark fwd+bwd of the 2x128 GRU (B=32, F=112) with a fixed T=20000 vs a T that changes every batch."""
import time

import numpy as np
import torch

from src.models.gru import StackedGRU

torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
m = StackedGRU().cuda()
opt = torch.optim.AdamW(m.parameters(), 1e-3)
rng = np.random.default_rng(0)
for name, lens in (("fixed", [20000] * 6), ("varying", list(rng.integers(19800, 20001, 6))),
                   ("fixed_again", [20000] * 6)):
    ts = []
    for T in lens:
        x = torch.randn(32, int(T), 112, device="cuda")
        torch.cuda.synchronize()
        t = time.time()
        p, _ = m(x)
        p.square().mean().backward()
        opt.step()
        opt.zero_grad()
        torch.cuda.synchronize()
        ts.append(time.time() - t)
    print(name, " ".join("%.2f" % v for v in ts), "mem_reserved_GB %.1f" % (torch.cuda.memory_reserved() / 1e9), flush=True)
