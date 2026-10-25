"""pooled_wpearson must equal the numpy metric monitor on the pooled masked rows and be differentiable."""
import numpy as np
import torch

from src.train import pooled_wpearson, weighted_pearson_np


def test_pooled_wpearson_matches_numpy():
    g = torch.Generator().manual_seed(0)
    B, T = 5, 300
    y = torch.randn(B, T, 2, generator=g) * 1.5
    p = (0.3 * y + torch.randn(B, T, 2, generator=g) + torch.randn(B, 1, 2, generator=g)).requires_grad_()
    mask = (torch.arange(T) >= 99)[None].expand(B, -1)
    rho = pooled_wpearson(p, y, mask)
    ref = np.mean([weighted_pearson_np(y[:, 99:, k].numpy().ravel(), p[:, 99:, k].detach().numpy().ravel())
                   for k in range(2)])
    assert abs(rho.item() - ref) < 1e-5, (rho.item(), ref)
    rho.backward()
    assert torch.isfinite(p.grad).all() and p.grad[:, :99].abs().max() == 0


if __name__ == "__main__":
    test_pooled_wpearson_matches_numpy()
    print("ok")
