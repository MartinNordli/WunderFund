"""hft-2 event-time path engine, numpy/python only (shipped in the submission as hft2_engine.py)."""
import numpy as np

# ---------------------------------------------------------------------------------------------------------
# Event-time path features. All are piecewise constant between events except the two microprice terms.
# Event space: e(t) = number of i0 events up to and including row t; window sums over the last n events are
# differences of event-space cumulative sums (index clamped at 0, CS[0] = 0, fixed divisors).
#   mom_n  = (sum of the last n decoded i0 moves) / sqrt(n),  n in MOM_N
#   rv16   = sqrt(sum of the last 16 m^2 / 16)
#   ac16   = sum_{last 16} m_k m_{k-1} / (sum_{last 16} m_k^2 + 0.1)          (bounce < 0 < trend)
#   sp1    = last decoded spread change, sp16 = sum of the last 16 / 4
#   i1_since = sum of decoded i1 moves since the last i0 event (clipped to +-I1_CLIP), i1_mom4 = (last 4 i1 moves) / 2
#   zt     = imbalance proxy w.x_t + b (linear, fitted on train to the next i0 move), every row
#   micro  = beta_e * zt, beta_e = sum_k z_{s_k - 1} m_k / (sum_k z_{s_k - 1}^2 + LAM) over i0 events so far
# ---------------------------------------------------------------------------------------------------------
MOM_N = (1, 2, 4, 8, 16)
W16 = 16
LAM = 4.0
I1_CLIP = 10.0
PATH_FEATURE_NAMES = [f"mom{n}" for n in MOM_N] + ["rv16", "ac16", "sp1", "sp16", "i1_since", "i1_mom4",
                                                   "zt", "micro"]
N_PATH = len(PATH_FEATURE_NAMES)
MOM_SCALE = [1.0 / n ** 0.5 for n in MOM_N]


class PathEngine:
    """Row-by-row numpy/python reference of path_features_torch (used by the submission and the tests).
    step() takes the row's decoded values (only read on event rows) and returns the feature vector."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.M, self.Q, self.A, self.S, self.Zm, self.Zz, self.M1 = ([0.0] for _ in range(7))
        self.mlast = 0.0
        self.R1 = 0.0
        self.R1_at0 = 0.0
        self.zprev = 0.0
        self.beta = 0.0
        self.fl = [0.0] * 11
        if not hasattr(self, "f"):
            self.f = np.zeros(N_PATH, np.float32)
            self.out = self.f[:11]  # the submission rebinds this to its GRU-input slice
        self.f[:] = 0.0
        self.out[:] = 0.0

    def step_event(self, ev0, m0, s0, ev1, m1):
        """Update on a row where the i0 and/or i1 price vector changed (uses zprev = z of the previous row).
        Writes the 11 event features into self.out (one slice assignment) and refreshes beta."""
        fl = self.fl
        if ev1:
            self.R1 += m1
            M1 = self.M1
            M1.append(M1[-1] + m1)
        if ev0:
            M, Q, A, S = self.M, self.Q, self.A, self.S
            M.append(M[-1] + m0)
            Q.append(Q[-1] + m0 * m0)
            A.append(A[-1] + m0 * self.mlast)
            self.mlast = m0
            S.append(S[-1] + s0)
            zp = self.zprev
            self.Zm.append(self.Zm[-1] + zp * m0)
            self.Zz.append(self.Zz[-1] + zp * zp)
            self.beta = self.Zm[-1] / (self.Zz[-1] + LAM)
            self.R1_at0 = self.R1
            e = len(M) - 1
            cm = M[-1]
            for j, n in enumerate(MOM_N):
                fl[j] = (cm - M[max(e - n, 0)]) * MOM_SCALE[j]
            i16 = max(e - W16, 0)
            q16 = Q[-1] - Q[i16]
            fl[5] = (max(q16, 0.0) / W16) ** 0.5
            fl[6] = (A[-1] - A[i16]) / (q16 + 0.1)
            fl[7] = S[-1] - S[e - 1]
            fl[8] = (S[-1] - S[i16]) / 4
        fl[9] = min(max(self.R1 - self.R1_at0, -I1_CLIP), I1_CLIP)
        M1 = self.M1
        fl[10] = (M1[-1] - M1[max(len(M1) - 5, 0)]) / 2
        self.out[:] = fl
        return self.out

    def step(self, ev0, m0, s0, ev1, m1, zt):
        """Full per-row reference: event update (if any), then the two per-row microprice terms."""
        f = self.f
        if ev0 or ev1:
            self.step_event(ev0, m0, s0, ev1, m1)
        f[11] = zt
        f[12] = self.beta * zt
        self.zprev = zt
        return f
