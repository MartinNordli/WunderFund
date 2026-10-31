"""deny-13 row-by-row episodic cache (numpy + dict), the inference counterpart of src/epcache.py.

CacheRow(w, b).step(x, new_seq) -> (N_FEAT,) float64 features for the current row; all state is reset
when new_seq is True. An outcome of row r enters its key's accumulators only at step r + H (after full
maturation), so the features at row s use rows <= s only.
"""
import numpy as np

HORIZONS = (50, 150, 500)
LAM = 3.0
GAP_CAP = 20000.0
NH = len(HORIZONS)
I0P_DP = np.r_[0:22, 44:48]
DP = np.arange(44, 48)


def _cols(base):
    return np.r_[base:base + 22, base + 22:base + 44, base + 44:base + 48, base + 48:base + 52]


I0_COLS, I1_COLS = _cols(0), _cols(52)
RING = max(HORIZONS) + 1


class CacheRow:
    def __init__(self, w, b):
        self.w, self.b = np.asarray(w, np.float64), float(b)
        self.reset()

    def reset(self):
        self.s = -1
        self.prev = None
        self.P = np.zeros(3)
        self.ringP = np.zeros((RING, 3))
        self.ringK = [None] * RING
        self.acc = [{}, {}]  # level -> key -> [cnt (NH,), sums (NH, 3), last]
        self.gsum = np.zeros((NH, 3))
        self.gn = np.zeros(NH)

    def step(self, x, new_seq):
        if new_seq:
            self.reset()
        self.s += 1
        s = self.s
        x = np.asarray(x, np.float32)
        if self.prev is not None:
            pv = self.prev
            if np.any(x[0:22] != pv[0:22]):
                d = x[I0_COLS].astype(np.float64) - pv[I0_COLS]
                self.P[0] += d @ self.w + self.b
                self.P[2] += 1.0
            if np.any(x[52:74] != pv[52:74]):
                d = x[I1_COLS].astype(np.float64) - pv[I1_COLS]
                self.P[1] += d @ self.w + self.b
        self.prev = x
        keys = (x[I0P_DP].tobytes(), x[DP].tobytes())
        slot = s % RING
        self.ringP[slot] = self.P
        self.ringK[slot] = keys
        # mature rows s - H
        for h, H in enumerate(HORIZONS):
            r = s - H
            if r < 0:
                continue
            o = self.P - self.ringP[r % RING]
            rk = self.ringK[r % RING]
            for lvl in range(2):
                a = self.acc[lvl][rk[lvl]]
                a[0][h] += 1.0
                a[1][h] += o
            self.gsum[h] += o
            self.gn[h] += 1.0
        g = np.where(self.gn[:, None] > 0, self.gsum / np.maximum(self.gn, 1.0)[:, None], 0.0)
        out = []
        for lvl in range(2):
            a = self.acc[lvl].get(keys[lvl])
            if a is None:
                a = [np.zeros(NH), np.zeros((NH, 3)), -1]
                self.acc[lvl][keys[lvl]] = a
            mean = (a[1] + LAM * g) / (a[0][:, None] + LAM)
            gap = GAP_CAP if a[2] < 0 else float(s - a[2])
            a[2] = s
            out.append(np.r_[np.log1p(a[0][0]), mean.T.ravel(), np.log1p(gap)])
        return np.concatenate(out)
