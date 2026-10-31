"""d-7 checks: the delayed-label teacher loss is wmse on y shifted by h rows (+ the D head MSE); the soft
student loss with the raw recipe targets (T = clip y, D = |clip y|) equals wmse (+ level term); the
read-out aligns teacher row r+h with label row r.
Run: python tests/test_distill.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from src.distill import readout  # noqa: E402
from src.train import loss_fn  # noqa: E402


def main():
    torch.manual_seed(0)
    B, T, h = 3, 400, 50
    y = torch.randn(B, T, 2) * 1.5
    y[0, 150, 1] = float("nan")
    pred4 = torch.randn(B, T, 4, requires_grad=True)
    steps = torch.arange(T)
    # teacher: target at row s is y[s-h], supervised rows s >= 99 + h
    mask_t = (steps >= 99 + h)[None].expand(B, -1)
    lt = loss_fn(pred4, y, mask_t, "teacher", 0.5, h)
    ys = y[:, :-h]
    ps = pred4[:, h:]
    mask_s = (torch.arange(T - h) >= 99)[None].expand(B, -1)
    ref = loss_fn(ps[..., :2], ys, mask_s, "wmse", 0.5)
    fin = torch.isfinite(ys)
    yc = torch.where(fin, ys, torch.zeros_like(ys)).clamp(-2, 2)
    m = mask_s[..., None].float() * fin
    ref = ref + (((ps[..., 2:] - yc.abs()) ** 2) * m).sum() / m.sum()
    assert torch.allclose(lt, ref, atol=1e-5), (float(lt), float(ref))
    lt.backward()
    assert torch.isfinite(pred4.grad).all()
    assert float(pred4.grad[:, :99 + h].abs().max()) == 0.0  # rows before 99+h get no gradient

    # soft student with raw-recipe targets == wmse
    pred = torch.randn(B, T, 2)
    mask = (steps >= 99)[None].expand(B, -1)
    ycl = y.clamp(-2, 2)
    soft = torch.cat([ycl, ycl.abs()], -1)
    for lam in (0.0, 0.5):
        a = loss_fn(pred, soft, mask, "soft", lam)
        b = loss_fn(pred, y, mask, "wmse", lam)
        assert torch.allclose(a, b, atol=1e-5), (lam, float(a), float(b))

    # read-out: teacher output at row r+h lands on row r
    p = np.zeros((1, T, 4), np.float32)
    p[0, :, 0] = np.arange(T)
    a = readout(p, h)
    assert np.isnan(a[0, :99]).all() and np.isnan(a[0, T - h:]).all()
    assert (a[0, 99:T - h, 0] == np.arange(99, T - h) + h).all()
    print("distill ok", float(lt))


if __name__ == "__main__":
    main()
