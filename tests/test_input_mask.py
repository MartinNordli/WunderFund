"""adj-3 checks: training-only input mask rates, event bits untouched, i1-volume block dropped as a
unit (x and e together), eval forward unchanged. Run: python tests/test_input_mask.py"""
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from src.models import gru_innov  # noqa: E402

NF = gru_innov.NF


def main():
    cfg = {"hidden": 16, "layers": 2, "seed": 2, "speckle_p": 0.15, "col_drop_p": 0.05, "i1vol_drop_p": 0.1}
    m = gru_innov.build(cfg)
    inp = torch.ones(400, 50, 2 * NF + 3)
    out = m.mask_inputs(inp)
    z = out[..., :2 * NF] == 0
    print("zero frac", float(z.float().mean()), "expected ~", 1 - 0.85 * 0.95 * (1 - 0.1 * 44 / 224))
    assert torch.all(out[..., 2 * NF:] == 1), "event bits must never be masked"
    # whole-sequence columns: zero on all rows
    dead = z.all(1)  # (B, 224)
    a, b = gru_innov.I1_VOL
    blk = torch.cat([dead[:, a:b], dead[:, NF + a:NF + b]], 1).all(1)
    print("seq col dead frac (non-i1vol)", float(dead[:, :a].float().mean()), "i1vol block frac", float(blk.float().mean()))
    assert 0.03 < float(dead[:, :a].float().mean()) < 0.07
    assert 0.05 < float(blk.float().mean()) < 0.16
    # eval mode / no aug: forward identical
    x = torch.randn(2, 30, NF)
    m.eval()
    m0 = gru_innov.build({"hidden": 16, "layers": 2})
    m0.load_state_dict(m.state_dict())
    m0.eval()
    with torch.no_grad():
        assert torch.equal(m(x)[0], m0(x)[0])
    m.train()
    with torch.no_grad():
        assert not torch.equal(m(x)[0], m0(x)[0])
    print("ok")


if __name__ == "__main__":
    main()
