"""sig-3: share of event rows (rows 99+) per component on 128 random train seqs and on 128 vault seqs (features only)."""
import numpy as np

from src.data import WARMUP, event_rows, load_split

groups = {"i0_price": np.r_[0:22], "i0_trade": np.r_[44:52], "i1_price": np.r_[52:74], "i1_trade": np.r_[96:104]}
for split in ("train", "vault"):
    X = load_split(split)["X"]
    idx = np.sort(np.random.default_rng(0).choice(len(X), 128, replace=False))
    tot = {k: [] for k in list(groups) + ["any"]}
    for i in range(0, 128, 32):
        x = np.asarray(X[idx[i:i + 32]])
        for k, c in groups.items():
            xe = x[:, :, c]
            tot[k].append((xe[:, 1:] != xe[:, :-1]).any(-1)[:, WARMUP - 1:].mean(1))
        tot["any"].append(event_rows(x)[:, WARMUP:].mean(1))
    for k, v in tot.items():
        v = np.concatenate(v)
        print(split, k, "mean %.3f q10 %.3f q50 %.3f q90 %.3f" % (v.mean(), *np.quantile(v, [0.1, 0.5, 0.9])))
