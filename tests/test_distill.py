"""Distillation target: loss_fn with [true | teacher] targets (src/train.py, src/distill.py).
Run: python tests/test_distill.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from src.distill import TargetView  # noqa: E402
from src.train import loss_fn  # noqa: E402


def test_alpha0_equals_plain_loss_and_weights_from_true_y():
    g = torch.Generator().manual_seed(0)
    pred = torch.randn(3, 50, 2, generator=g)
    y = 2 * torch.randn(3, 50, 2, generator=g)
    y[0, 5, 1] = float("nan")
    t = torch.randn(3, 50, 2, generator=g)
    mask = torch.ones(3, 50, dtype=torch.bool)
    yt = torch.cat([y, t], -1)
    a = loss_fn(pred, y, mask, "wmse")
    b = loss_fn(pred, yt, mask, "wmse", alpha=0.0)
    assert torch.allclose(a, b)
    # alpha = 1: pure teacher target, still weighted by |clip(true y)|
    w = torch.nan_to_num(y).clamp(-2, 2).abs()
    ref = ((pred - t.clamp(-2, 2)) ** 2 * w).sum() / w.sum()
    assert torch.allclose(loss_fn(pred, yt, mask, "wmse", alpha=1.0), ref)


def test_target_view_indexing():
    y = np.arange(4 * 6 * 2, dtype=np.float32).reshape(4, 6, 2)
    t = (-y).astype(np.float16)
    v = TargetView(y, t)
    out = v[np.array([1, 3]), slice(2, 5)]
    assert out.shape == (2, 3, 4) and out.dtype == np.float32
    assert np.array_equal(out[..., :2], y[[1, 3], 2:5])
    assert np.array_equal(out[..., 2:], -y[[1, 3], 2:5])


if __name__ == "__main__":
    test_alpha0_equals_plain_loss_and_weights_from_true_y()
    test_target_view_indexing()
    print("test_distill ok")
