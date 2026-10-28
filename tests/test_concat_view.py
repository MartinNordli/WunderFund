"""ConcatSeqs (src/data.py) indexing == the per-split arrays, on in-memory arrays and on memmaps, plus the
BatchLoader path (sorted global indices) and the NaN-masked loss.
Run: python tests/test_concat_view.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.getcwd())
from src.data import BatchLoader, ConcatSeqs  # noqa: E402


def check(parts):
    v = ConcatSeqs(parts, ["a", "b", "c"])
    ref = np.concatenate([np.asarray(p) for p in parts])
    assert v.shape == ref.shape and len(v) == len(ref) and v.dtype == ref.dtype
    rng = np.random.default_rng(0)
    for g in range(len(ref)):  # scalar index (python int and numpy int)
        assert np.array_equal(v[g], ref[g]) and np.array_equal(v[np.int64(g)], ref[g])
    for _ in range(50):  # arbitrary-order, sorted, and cross-part index arrays, with and without slices
        idx = rng.choice(len(ref), int(rng.integers(1, len(ref) + 1)), replace=False)
        for ii in (idx, np.sort(idx)):
            assert np.array_equal(v[ii], ref[ii])
            s = int(rng.integers(0, ref.shape[1]))
            assert np.array_equal(v[ii, s:s + 3], ref[ii, s:s + 3])
            assert np.array_equal(v[ii, :], ref[ii, :])
    assert v[np.array([], dtype=np.int64)].shape == (0, *ref.shape[1:])
    o = v.offsets
    assert v.split_counts(np.arange(len(ref))) == {"a": o[1], "b": o[2] - o[1], "c": o[3] - o[2]}
    assert v.split_counts([0, o[1], o[2], o[2]]) == {"a": 1, "b": 1, "c": 2}
    for bad in (-1, len(ref)):
        try:
            v[np.array([bad])]
            raise AssertionError("out-of-range index accepted")
        except IndexError:
            pass
    # BatchLoader over the views yields exactly the per-split rows (y aligned with X)
    vy = ConcatSeqs([p[..., :2] for p in parts], ["a", "b", "c"])
    idx = rng.choice(len(ref), len(ref) - 1, replace=False)
    seen = []
    for xb, yb, s in BatchLoader(v, vy, idx, 4, shuffle=True, seed=1):  # (window crops assume T=20000)
        assert xb.shape[1:] == ref.shape[1:] and s == 0
        seen.append(xb[:, 0, 0])
        assert np.array_equal(yb, xb[..., :2])
    got = np.sort(np.concatenate(seen))
    assert np.array_equal(got, np.sort(ref[idx, 0, 0]))
    return v


def check_loss():
    import torch
    from src.train import loss_fn
    torch.manual_seed(0)
    pred, y = torch.randn(2, 30, 2), torch.randn(2, 30, 2)
    mask = torch.ones(2, 30, dtype=torch.bool)
    for kind in ("mse", "wmse"):
        y2 = y.clone()
        y2[1, 10:20] = float("nan")
        y2[0, 3, 1] = float("nan")
        m2 = mask.clone()
        keep = torch.isfinite(y2)
        a = loss_fn(pred, y2, m2, kind)
        # reference: the same loss over finite targets only
        yc = y.clamp(-2, 2)
        w = (keep.float() if kind == "mse" else keep.float() * yc.abs())
        b = ((pred - yc) ** 2 * w).sum() / w.sum()
        assert torch.isfinite(a) and torch.allclose(a, b), (kind, a, b)
        assert torch.equal(loss_fn(pred, y, mask, kind), loss_fn(pred, y.clone(), mask, kind))


def main():
    rng = np.random.default_rng(0)
    shapes = [(7, 11, 3), (1, 11, 3), (5, 11, 3)]
    parts = [rng.standard_normal(s).astype(np.float32) for s in shapes]
    for i, p in enumerate(parts):  # make column 0 a unique id per row so BatchLoader checks are exact
        p[:, :, 0] = np.arange(len(p))[:, None] + 100 * i
    check(parts)
    with tempfile.TemporaryDirectory() as d:
        mm = []
        for i, p in enumerate(parts):
            np.save(f"{d}/p{i}.npy", p)
            mm.append(np.load(f"{d}/p{i}.npy", mmap_mode="r"))
        v = check(mm)
        assert type(v[np.array([0, 8])]) is np.ndarray
    check_loss()
    print("ALL OK")


if __name__ == "__main__":
    main()
