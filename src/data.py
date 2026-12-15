"""Data access for data/dev/ memmaps. Arrays are [sequence, step, ...] in *_ids.npy order.

Available splits: train (features + labels + OOF folds), search and vault (features only).
Labels for search and vault are sealed; never look for them.
"""
import json
import os
import queue
import threading
from pathlib import Path

import numpy as np

SEQ_LEN, WARMUP, NF = 20_000, 99, 112


def data_dir() -> Path:
    return Path(os.environ.get("WF_DATA", Path(__file__).resolve().parents[1] / "data" / "dev"))


def meta() -> dict:
    return json.loads((data_dir() / "meta.json").read_text())


def load_split(name: str):
    """Returns dict with X (memmap), ids, and for train: y (memmap), folds."""
    d = data_dir()
    out = {"X": np.load(d / f"{name}_X.npy", mmap_mode="r"), "ids": np.load(d / f"{name}_ids.npy")}
    if name == "train":
        out["y"] = np.load(d / "train_y.npy", mmap_mode="r")
        out["folds"] = np.load(d / "train_folds.npy")
    return out


class ConcatSeqs:
    """Read-only view that concatenates arrays along axis 0 (sequences) without copying them.

    Global sequence index g maps to part k = searchsorted(offsets, g) and local index g - offsets[k].
    Supports the indexing used by BatchLoader / fit_ar1 / score_internal: view[int], view[int_array],
    view[int_array, slice] (any index order; each part is read with its local indices sorted, then
    the rows are placed back in the requested order). Returns ndarrays, never memmaps.
    """

    def __init__(self, parts, names=None):
        self.parts = list(parts)
        self.names = list(names) if names is not None else [str(i) for i in range(len(self.parts))]
        tail = {p.shape[1:] for p in self.parts}
        assert len(tail) == 1, f"parts disagree on trailing shape: {tail}"
        self.offsets = np.cumsum([0] + [len(p) for p in self.parts])
        self.shape = (int(self.offsets[-1]), *self.parts[0].shape[1:])
        self.dtype = self.parts[0].dtype
        self.ndim = len(self.shape)

    def __len__(self):
        return self.shape[0]

    def split_of(self, idx):
        """Part number of each global index."""
        idx = np.asarray(idx)
        if np.any(idx < 0) or np.any(idx >= len(self)):
            raise IndexError("global sequence index out of range")
        return np.searchsorted(self.offsets, idx, side="right") - 1

    def split_counts(self, idx):
        k = self.split_of(idx)
        return {n: int((k == i).sum()) for i, n in enumerate(self.names)}

    def __getitem__(self, key):
        rest = ()
        if isinstance(key, tuple):
            key, rest = key[0], key[1:]
        if np.isscalar(key):
            g = int(key)
            k = int(self.split_of(g))
            return np.asarray(self.parts[k][(g - self.offsets[k], *rest)])
        idx = np.asarray(key)
        if idx.dtype == bool or idx.ndim != 1:
            raise TypeError("ConcatSeqs supports int or 1-d integer index arrays on axis 0")
        k = self.split_of(idx)
        out = None
        for i in np.unique(k):
            pos = np.where(k == i)[0]
            loc = idx[pos] - self.offsets[i]
            order = np.argsort(loc, kind="stable")
            chunk = np.asarray(self.parts[i][(loc[order], *rest)])
            if out is None:
                out = np.empty((len(idx), *chunk.shape[1:]), dtype=chunk.dtype)
            out[pos[order]] = chunk
        if out is None:  # empty index
            out = np.asarray(self.parts[0][(idx, *rest)])
        return out


def full_train_view(full_labels):
    """(X, y) ConcatSeqs over train + the listed splits, labels of the extra splits from $WF_LABELS.

    Fails loudly if WF_LABELS is unset, a label file is missing, or shapes disagree: a full-data
    config must never silently fall back to train-only. Label files are memory-mapped read-only."""
    if not full_labels:
        raise ValueError("full_labels must list at least one split")
    lab = os.environ.get("WF_LABELS")
    if not lab:
        raise RuntimeError("cfg.full_labels is set but WF_LABELS is not: run via bin/train_full")
    tr = load_split("train")
    Xs, ys, names = [tr["X"]], [tr["y"]], ["train"]
    for split in full_labels:
        if split not in ("search", "vault"):
            raise ValueError(f"full_labels: unknown split {split!r}")
        f = Path(lab) / f"{split}_y.npy"
        if not f.is_file():
            raise FileNotFoundError(f"full_labels: missing label file {f}")
        X = np.load(data_dir() / f"{split}_X.npy", mmap_mode="r")
        y = np.load(f, mmap_mode="r")
        if y.shape != (*X.shape[:2], 2) or y.dtype != np.float32:
            raise ValueError(f"{f}: shape/dtype {y.shape}/{y.dtype} != {(*X.shape[:2], 2)}/float32")
        Xs.append(X); ys.append(y); names.append(split)
    return ConcatSeqs(Xs, names), ConcatSeqs(ys, names)


def required_mask(n_steps: int = SEQ_LEN) -> np.ndarray:
    return np.arange(n_steps) >= WARMUP


def crop_starts(rng, n, crop):
    """n crop starts: 0 with prob crop['p_full'], else uniform integer in [1, crop['max_start']]."""
    full = rng.random(n) < crop.get("p_full", 0.5)
    s0 = rng.integers(1, crop.get("max_start", 10_000) + 1, size=n)
    return np.where(full, 0, s0).astype(np.int64)


def shift_to_start(X, y, s0):
    """Row i of the batch becomes X[i, s0_i:] followed by zero padding (y: NaN padding), in place.
    The window is a fresh sequence starting at s0_i: the model resets all state at row 0 of the batch,
    and the padded tail (after the window) is causal-only and never supervised."""
    T = X.shape[1]
    for i, s in enumerate(s0):
        if s:
            X[i, :T - s] = X[i, s:].copy()
            X[i, T - s:] = 0
            if y is not None:
                y[i, :T - s] = y[i, s:].copy()
                y[i, T - s:] = np.nan
    return X, y


def crop_mask(s0, T, warmup=WARMUP):
    """(B, T) bool: supervised rows of each cropped window = window rows >= warmup and < T - s0."""
    r = np.arange(T)[None]
    return (r >= warmup) & (r < T - np.asarray(s0)[:, None])


class BatchLoader:
    """Yields (X, y) float32 batches of whole sequences from memmaps, prefetching in a thread.

    idx: sequence indices to sample from. window: optional (length) random crop; crops keep
    step alignment information via the returned start offsets.
    """

    def __init__(self, X, y, idx, batch_size, shuffle=True, seed=0, window=None, prefetch=3, crop=None):
        self.X, self.y, self.idx = X, y, np.asarray(idx)
        self.bs, self.shuffle, self.window = batch_size, shuffle, window
        self.rng = np.random.default_rng(seed)
        self.prefetch = prefetch
        # crop (r4-crop): per-sequence random start s0 (0 with prob p_full, else uniform in
        # [1, max_start]), drawn from a separate RNG so the batch order matches the uncropped run.
        self.crop = crop
        self.crop_rng = np.random.default_rng([seed, 4242]) if crop else None

    def __len__(self):
        return (len(self.idx) + self.bs - 1) // self.bs

    def _batches(self):
        order = self.rng.permutation(self.idx) if self.shuffle else self.idx
        for i in range(0, len(order), self.bs):
            b = np.sort(order[i:i + self.bs])  # sorted reads are faster on memmaps
            if self.window:
                s = int(self.rng.integers(0, SEQ_LEN - self.window + 1))
                sl = slice(s, s + self.window)
            else:
                s, sl = 0, slice(None)
            X = np.ascontiguousarray(self.X[b, sl])
            y = np.ascontiguousarray(self.y[b, sl]) if self.y is not None else None
            if self.crop:
                s0 = crop_starts(self.crop_rng, len(b), self.crop)
                X, y = shift_to_start(X, y, s0)
                yield X, y, s0
                continue
            yield X, y, s

    def __iter__(self):
        q = queue.Queue(self.prefetch)
        sentinel = object()

        def work():
            for item in self._batches():
                q.put(item)
            q.put(sentinel)

        threading.Thread(target=work, daemon=True).start()
        while (item := q.get()) is not sentinel:
            yield item
