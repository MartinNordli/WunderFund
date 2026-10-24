"""Quick look at raw values of a few train sequences (sanity / orientation only)."""
import json, os
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
X = np.load(f"{D}/train_X.npy", mmap_mode="r")
Y = np.load(f"{D}/train_y.npy", mmap_mode="r")
names = json.load(open(f"{D}/meta.json"))["features"]
np.set_printoptions(linewidth=250, precision=4, suppress=True)
for s in [0, 1]:
    x = np.asarray(X[s, :2000])
    print("=== seq", s)
    for r in [0, 1, 2, 100, 1000]:
        print("step", r)
        for g0 in range(0, 112, 11 if False else 22):
            pass
        row = x[r]
        print(" i0_p  bid", row[0:11]); print(" i0_p  ask", row[11:22])
        print(" i0_v  bid", row[22:33]); print(" i0_v  ask", row[33:44])
        print(" i0_dp", row[44:48], "dv", row[48:52])
        print(" i1_p  bid", row[52:63]); print(" i1_p  ask", row[63:74])
        print(" i1_v bid", row[74:85]); print(" i1_v ask", row[85:96])
        print(" i1_dp", row[96:100], "dv", row[100:104])
        print(" a", row[104:112])
        print(" y", Y[s, r])
    # per feature summary in seq
    print("per-feature min/max/nunique over first 2000 steps")
    for j in range(112):
        c = x[:, j]
        print(f"{names[j]:8s} min={c.min():10.4f} max={c.max():10.4f} mean={c.mean():10.4f} nuniq={len(np.unique(c)):5d} fracchg={np.mean(np.diff(c)!=0):.3f}")
