"""d-3 checks for the level-decoupled loss: lambda=0 equals plain wmse; the within-sequence term is
invariant to a per-(sequence, target) constant shift of pred, and is zero when pred = y + const.
Run: python tests/test_level_loss.py"""
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from src.train import loss_fn, within_seq_loss  # noqa: E402


def main():
    torch.manual_seed(0)
    B, T = 4, 300
    y = torch.randn(B, T, 2) * 1.5
    y[0, 150, 1] = float("nan")
    pred = torch.randn(B, T, 2, requires_grad=True)
    mask = (torch.arange(T) >= 99)[None].expand(B, -1)
    base = loss_fn(pred, y, mask, "wmse")
    assert torch.allclose(base, loss_fn(pred, y, mask, "wmse", 0.0))
    full = loss_fn(pred, y, mask, "wmse", 0.5)
    fin = torch.isfinite(y)
    yc = torch.where(fin, y, torch.zeros_like(y)).clamp(-2, 2)
    w = mask[..., None].float() * yc.abs() * fin
    # brute-force per-sequence reference
    ref = 0.0
    for b in range(B):
        for k in range(2):
            ww, yy, ff = w[b, :, k], yc[b, :, k], pred[b, :, k]
            yb, fb = (ww * yy).sum() / ww.sum(), (ww * ff).sum() / ww.sum()
            ref = ref + (ww * ((yy - yb) - (ff - fb)) ** 2).sum()
    ref = ref / w.sum()
    assert torch.allclose(full - base, 0.5 * ref, atol=1e-5), (float(full - base), float(0.5 * ref))
    shift = torch.randn(B, 1, 2)
    a = within_seq_loss(pred, yc, w, w.sum())
    b = within_seq_loss(pred + shift, yc, w, w.sum())
    assert torch.allclose(a, b, atol=1e-5)
    z = within_seq_loss(yc + shift, yc, w, w.sum())
    assert float(z) < 1e-8
    full.backward()
    assert torch.isfinite(pred.grad).all()
    print("level loss ok", float(base), float(full))


if __name__ == "__main__":
    main()
