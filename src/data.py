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


class BatchLoader:
    """Yields (X, y) float32 batches of whole sequences from memmaps, prefetching in a thread.

    idx: sequence indices to sample from. window: optional (length) random crop; crops keep
    step alignment information via the returned start offsets.
    """

    def __init__(self, X, y, idx, batch_size, shuffle=True, seed=0, window=None, prefetch=3):
        self.X, self.y, self.idx = X, y, np.asarray(idx)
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
