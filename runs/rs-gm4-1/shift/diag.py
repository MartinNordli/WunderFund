"""Balance check (features only): standardized mean difference train->vault, unweighted vs weighted."""
import json
import numpy as np

d = "/cluster/home/martnal/WunderFund/runs/rs-gm4-1/shift/"
names = json.load(open("/cluster/home/martnal/WunderFund/data/dev/meta.json"))["features"]
cols = [f"{s}:{n}" for s in ("mean", "std", "absdiff", "fracchg") for n in names]
St, Sv = np.load(d + "summ_train.npy").astype(np.float64), np.load(d + "summ_vault.npy").astype(np.float64)
folds = np.load("/cluster/home/martnal/WunderFund/data/dev/train_folds.npy")
idx = np.arange(len(folds)); val = idx[folds == 0][:256]; fit = np.setdiff1d(idx, val)
St = St[fit]
sd = np.sqrt(0.5 * (St.var(0) + Sv.var(0))) + 1e-12
out = {}
for tau in ("0.25", "0.5"):
    w = np.load(d + f"weights_tau{tau}.npy")[fit].astype(np.float64)
    mw = (St * w[:, None]).sum(0) / w.sum()
    out[tau] = np.abs(Sv.mean(0) - mw) / sd
smd0 = np.abs(Sv.mean(0) - St.mean(0)) / sd
top = np.argsort(-smd0)[:10]
rep = {"mean_smd": {"unweighted": round(float(smd0.mean()), 4),
                    **{f"tau{t}": round(float(v.mean()), 4) for t, v in out.items()}},
       "max_smd": {"unweighted": round(float(smd0.max()), 4),
                   **{f"tau{t}": round(float(v.max()), 4) for t, v in out.items()}},
       "top10_unweighted": [{"col": cols[j], "unw": round(float(smd0[j]), 3),
                             **{f"tau{t}": round(float(v[j]), 3) for t, v in out.items()}} for j in top]}
j = cols.index("fracchg:i0_p0")
w5 = np.load(d + "weights_tau0.5.npy")[fit].astype(np.float64)
rep["fracchg_i0_p0"] = {"train": round(float(St[:, j].mean()), 4),
                        "train_w0.5": round(float((St[:, j] * w5).sum() / w5.sum()), 4),
                        "vault": round(float(Sv[:, j].mean()), 4)}
json.dump(rep, open(d + "balance.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
