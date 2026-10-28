"""thin_batch (sig-3): event rows and warm-up rows are always kept, kept rows keep their own labels and order,
the event pattern of the compacted sequence equals the original one on kept rows, and padding is masked."""
import numpy as np

from src.data import WARMUP, event_rows, load_split, thin_batch


def check(X, y, seed=0):
    rng = np.random.default_rng(seed)
    Xo, yo, valid, frac = thin_batch(X, y, rng, 0.5)
    ev = event_rows(X)
    for b in range(len(X)):
        n = int(valid[b].sum())
        assert valid[b, :n].all() and not valid[b, n:].any()
        # recover the kept original indices by matching (X, y) rows in order
        k = []
        j = 0
        for i in range(n):
            while not (np.array_equal(X[b, j], Xo[b, i]) and np.array_equal(y[b, j], yo[b, i])):
                assert j >= WARMUP and not ev[b, j], "an event or warm-up row was deleted"
                j += 1
            k.append(j)
            j += 1
        assert all(not ev[b, jj] and jj >= WARMUP for jj in range(j, X.shape[1])), "deleted tail has events"
        k = np.array(k)
        assert (k[:WARMUP] == np.arange(WARMUP)).all()
        ev_new = event_rows(Xo[b:b + 1, :n])[0]
        assert (ev_new == ev[b, k]).all(), "event pattern changed by compaction"
        assert abs(frac[b] - n / X.shape[1]) < 1e-12
    return frac


def test_synthetic():
    rng = np.random.default_rng(1)
    B, T, F = 4, 600, 112
    X = np.repeat(rng.normal(size=(B, 1, F)).astype(np.float32), T, 1)
    jumps = rng.random((B, T)) < 0.3
    X = X + np.cumsum(jumps, 1)[..., None].astype(np.float32) * (np.arange(F) % 3 == 0)
    X[:, :, 22:44] += rng.normal(size=(B, T, 22)).astype(np.float32)  # volumes change every row: still quiet
    y = rng.normal(size=(B, T, 2)).astype(np.float32)
    frac = check(X, y)
    assert (frac < 1).all()


def test_real():
    tr = load_split("train")
    X = np.asarray(tr["X"][:2, :3000])
    y = np.asarray(tr["y"][:2, :3000])
    frac = check(X, y)
    ev = event_rows(X)[:, WARMUP:]
    print("event share", ev.mean(1), "kept frac", frac)


if __name__ == "__main__":
    test_synthetic()
    test_real()
    print("ok")
