"""d-8: vectorised event/age and EMA smoothing match a naive row-by-row reference (the solution.py logic)."""
import numpy as np

from src.smooth import WARMUP, event_age, smooth


def naive(Xp, p, beta, edges=(10, 100)):
    n, T, _ = Xp.shape
    beta = np.asarray(beta, dtype=np.float32)
    omb = (np.float32(1) - beta).astype(np.float32)
    out = np.zeros_like(p)
    for i in range(n):
        age, qinit, q = 0, False, np.zeros(2, np.float32)
        for s in range(T):
            if s > 0:
                age = 0 if (Xp[i, s] != Xp[i, s - 1]).any() else age + 1
            if s < WARMUP:
                continue
            if age == 0 or not qinit:
                q = p[i, s].copy()
                qinit = True
            else:
                b = 0 if age < edges[0] else (1 if age < edges[1] else 2)
                q = q * beta[b] + p[i, s] * omb[b]
            out[i, s] = q
    return out


def test_smooth_matches_naive():
    rng = np.random.default_rng(0)
    n, T = 3, 600
    Xp = np.zeros((n, T, 22), np.float32)
    for i in range(n):
        ch = rng.random(T) < [0.3, 0.02, 0.005][i]
        Xp[i] = np.cumsum(ch)[:, None] * np.ones(22, np.float32)
    p = rng.standard_normal((n, T, 2)).astype(np.float32)
    beta = np.array([[0.3, 0.5], [0.8, 0.6], [0.95, 0.9]], np.float32)
    _, age = event_age(Xp)
    a = smooth(p, age, beta)
    b = naive(Xp, p, beta)
    assert np.array_equal(a, b)
    assert np.array_equal(smooth(p, age, np.zeros((3, 2)))[:, WARMUP:], p[:, WARMUP:])


if __name__ == "__main__":
    test_smooth_matches_naive()
    print("ok")
