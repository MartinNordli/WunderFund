"""sig-2 data peek (train split only): event rates, -0.0 presence, dv persistence, feature scales."""
import numpy as np
from src.data import load_split

tr = load_split("train")
X = np.asarray(tr["X"][:48])  # (48, T, 112)
np.set_printoptions(precision=3, suppress=True, linewidth=200)
xi = X.view(np.int32)
print("neg-zero count cols 0-21:", int((xi[..., :22] == np.int32(-2**31)).sum()), " cols 52-73:", int((xi[..., 52:74] == np.int32(-2**31)).sum()))
ev_f = (X[:, 1:, :22] != X[:, :-1, :22]).any(-1)
ev_b = (xi[:, 1:, :22] != xi[:, :-1, :22]).any(-1)
print("float vs bitwise event mismatch:", int((ev_f != ev_b).sum()))
print("i0 event rate per seq:", np.round(ev_f.mean(1), 3))
print("max events/seq:", ev_f.sum(1).max())
ev1 = (X[:, 1:, 52:74] != X[:, :-1, 52:74]).any(-1)
print("i1 event rate mean:", ev1.mean(), " both:", (ev1 & ev_f).mean())
for name, a, b in [("i0 dp", 44, 48), ("i0 dv", 48, 52), ("i1 dv", 100, 104), ("a", 104, 112)]:
    ch = (X[:, 1:, a:b] != X[:, :-1, a:b])
    print(name, "per-col change rate", ch.mean((0, 1)), " zero frac", (X[..., a:b] == 0).mean((0, 1)))
print("col std:\n", X.reshape(-1, 112).std(0))
print("col mean:\n", X.reshape(-1, 112).mean(0))
print("sample i0 rows 1000-1010 cols 0..3, 11..13, 22..24, 44..51, 104..111")
print(X[0, 1000:1012][:, [0, 1, 2, 11, 12, 22, 23, 33, 44, 45, 46, 47, 48, 49, 50, 51, 106, 107]])
# epoch length distribution
L = []
for s in range(len(X)):
    p = np.flatnonzero(ev_f[s]) + 1
    L.append(np.diff(p))
L = np.concatenate(L)
print("epoch length quantiles", np.quantile(L, [0.1, 0.5, 0.9, 0.99, 0.999]), "max", L.max())
