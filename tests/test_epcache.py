"""deny-13: the vectorized cache features equal the row-by-row reference, and are causal."""
import numpy as np

from src.data import load_split
from src.epcache import N_FEAT, seq_features
from src.solution_epcache import CacheRow


def _decoder():
    rng = np.random.default_rng(0)
    return rng.normal(size=52) * 0.1, 0.01


def test_vectorized_matches_rowwise_and_causal():
    X = load_split("train")["X"]
    x = np.asarray(X[3, :3000])
    w, b = _decoder()
    V = seq_features(x, w, b)
    assert V.shape == (3000, N_FEAT)
    c = CacheRow(w, b)
    R = np.stack([c.step(x[s], s == 0) for s in range(len(x))])
    assert np.max(np.abs(V - R)) < 1e-6, np.max(np.abs(V - R))
    # causality: features of the first 1500 rows do not change when the future rows change
    x2 = x.copy()
    x2[1500:] = x2[1500:][::-1]
    V2 = seq_features(x2, w, b)
    assert np.max(np.abs(V[:1500] - V2[:1500])) < 1e-9
    # reset on new sequence
    R2 = np.stack([c.step(x[s], s == 0) for s in range(200)])
    assert np.max(np.abs(R2 - R[:200])) < 1e-12
