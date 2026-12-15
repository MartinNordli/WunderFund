import numpy as np
R = "/cluster/home/martnal/WunderFund/runs/cons-d6-1/"
a = np.load(R + "logs/check_rowbyrow_preds.npy")
b = np.load(R + "preds/search.npy", mmap_mode="r")[:1]
a = a.reshape(b.shape)
print("rowbyrow vs batched max abs diff", float(np.abs(a[:, 99:] - b[:, 99:]).max()), a.shape)
