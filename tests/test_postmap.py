"""c-9 output map: identity, closed form, statistics vs eval/metric.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from src.postmap import SeqStats, apply_map, score  # noqa: E402
from metric import weighted_pearson  # noqa: E402


def test_identity_and_closed_form():
    rng = np.random.default_rng(0)
    p = rng.normal(0, 0.5, (3, 50, 2)).astype(np.float32)
    assert np.allclose(apply_map(p, 1.0, np.inf), p, atol=1e-7)
    b, s = 1.1, 0.8
    c, d = (p[..., 0] + p[..., 1]) / 2, (p[..., 0] - p[..., 1]) / 2
    ref = np.stack([s * np.tanh((c + b * d) / s), s * np.tanh((c - b * d) / s)], -1)
    assert np.allclose(apply_map(p, b, s), ref, atol=1e-6)
    assert np.all(apply_map(np.zeros((4, 2), np.float32), b, s) == 0)


def test_stats_match_metric():
    rng = np.random.default_rng(1)
    Y = rng.normal(0, 1, (4, 300, 2)).astype(np.float32)
    P = (0.3 * Y + rng.normal(0, 1, Y.shape)).astype(np.float32)
    got = score(SeqStats(Y)(P))
    ref = np.mean([weighted_pearson(Y[..., k].ravel(), P[..., k].ravel()) for k in range(2)])
    assert abs(got - ref) < 1e-10


if __name__ == "__main__":
    test_identity_and_closed_form()
    test_stats_match_metric()
    print("ok")
