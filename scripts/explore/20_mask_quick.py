"""Quick structure of the official vault is_scored mask (data/dev/vault_mask.npy; analysis only, D4)."""
import numpy as np, os, json
D = os.environ.get("WF_DATA", "data/dev")
M = np.load(f"{D}/vault_mask.npy")
print(M.shape, M.dtype, M.sum(), M[:, :99].sum())
sh = M.mean(1)
print("per-seq share quantiles", np.quantile(sh, [0, .01, .05, .25, .5, .75, .95, .99, 1]).round(4))
print("n seq with 0 scored", (sh == 0).sum(), "n all scored", (sh == 1).sum())
cnt = M.sum(1)
vals, c = np.unique(cnt, return_counts=True)
o = np.argsort(-c)[:15]; print("most common counts", list(zip(vals[o].tolist(), c[o].tolist())), "n distinct", len(vals))
st = M.mean(0)
print("by step bins of 1000", [round(float(st[a:a+1000].mean()), 4) for a in range(0, 20000, 1000)])
print("steps 95-130 share", st[95:130].round(3))
print("last steps", st[-10:].round(3))
runs_t, runs_f, firsts, lasts, nruns = [], [], [], [], []
for i in range(M.shape[0]):
    m = M[i].astype(np.int8)
    d = np.diff(np.r_[0, m, 0])
    s = np.where(d == 1)[0]; e = np.where(d == -1)[0]
    runs_t += list(e - s); nruns.append(len(s))
    if len(s):
        firsts.append(s[0]); lasts.append(e[-1] - 1)
        runs_f += list(s[1:] - e[:-1])
runs_t = np.array(runs_t); runs_f = np.array(runs_f)
print("n runs per seq quantiles", np.quantile(nruns, [0, .05, .5, .95, 1]))
print("True run len quantiles", np.quantile(runs_t, [0, .05, .25, .5, .75, .95, .99, 1]))
v, c = np.unique(runs_t, return_counts=True); o = np.argsort(-c)[:15]; print("True run len common", list(zip(v[o].tolist(), c[o].tolist())))
if len(runs_f):
    print("False gap quantiles", np.quantile(runs_f, [0, .05, .25, .5, .75, .95, .99, 1]))
    v, c = np.unique(runs_f, return_counts=True); o = np.argsort(-c)[:15]; print("gap common", list(zip(v[o].tolist(), c[o].tolist())))
print("first scored step q", np.quantile(firsts, [0, .05, .5, .95, 1]), "last", np.quantile(lasts, [0, .05, .5, .95, 1]))
idx = np.where(M)[1]
for k in (2, 5, 10, 100, 1000):
    print("mod", k, (np.bincount(idx % k, minlength=k)[:10] / len(idx)).round(4))
