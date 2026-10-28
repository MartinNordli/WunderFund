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


def required_mask(n_steps: int = SEQ_LEN) -> np.ndarray:
    return np.arange(n_steps) >= WARMUP


# Event columns for time-compression thinning (idea sig-3): i0 price vector (0-21), i0 trade group
# (44-51), i1 price vector (52-73), i1 trade group (96-103). Volume-only and a0-a7 changes are "quiet".
EVENT_COLS = np.r_[0:22, 44:52, 52:74, 96:104]


def event_rows(X):
    """X: (B, T, F). True where any event column differs from the previous row (row 0: True)."""
    xe = X[:, :, EVENT_COLS]
    ev = np.ones(X.shape[:2], bool)
    ev[:, 1:] = (xe[:, 1:] != xe[:, :-1]).any(-1)
    return ev


def thin_batch(X, y, rng, q_max=0.5):
    """Epoch-preserving time compression (sig-3). Per sequence draw q ~ U(0, q_max) and delete each quiet
    required row (step >= WARMUP, no event-column change) with probability q. Warm-up rows 0-98 and every
    event row are kept. Kept rows are compacted in their original order with their own labels and the batch
    is right-padded with zeros. Since a deleted row repeats its predecessor's event columns, the change
    pattern of the kept rows is exactly the original one.

    Returns X', y', valid (B, T') bool (False on padding), and the kept fraction per sequence."""
    B, T = X.shape[:2]
    ev = event_rows(X)
    keep = ev | (rng.random((B, T)) >= rng.uniform(0.0, q_max, (B, 1)))
    keep[:, :WARMUP] = True
    lens = keep.sum(1)
    L = int(lens.max())
    Xo = np.zeros((B, L, X.shape[2]), X.dtype)
    yo = np.zeros((B, L, y.shape[2]), y.dtype)
    valid = np.zeros((B, L), bool)
    for b in range(B):
        k = np.flatnonzero(keep[b])
        Xo[b, :len(k)] = X[b, k]
        yo[b, :len(k)] = y[b, k]
        valid[b, :len(k)] = True
    return Xo, yo, valid, lens / T


class BatchLoader:
    """Yields (X, y) float32 batches of whole sequences from memmaps, prefetching in a thread.

    idx: sequence indices to sample from. window: optional (length) random crop; crops keep
    step alignment information via the returned start offsets.
    """

    def __init__(self, X, y, idx, batch_size, shuffle=True, seed=0, window=None, prefetch=3, thin_q=None):
        self.X, self.y, self.idx = X, y, np.asarray(idx)
        self.thin_q = thin_q  # if set: yield (X, y, start, valid) with quiet rows thinned (thin_batch)
        self.bs, self.shuffle, self.window = batch_size, shuffle, window
        self.rng = np.random.default_rng(seed)
        self.prefetch = prefetch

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
            if self.thin_q:
                X, y, valid, _ = thin_batch(X, y, self.rng, self.thin_q)
                yield X, y, s, valid
            else:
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
