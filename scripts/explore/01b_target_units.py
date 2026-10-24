"""Target discreteness: per-sequence unit u (targets are integer multiples of u), unit groups,
joint integer distribution of (t0/u, t1/u), t0+t1, and run lengths. All train-split sequences.
Outputs runs/explore/target_units.json.
"""
import json, os, time
from collections import Counter
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/explore")
t_ = time.time()
Y = np.asarray(np.load(f"{D}/train_y.npy", mmap_mode="r")[:, 99:, :], dtype=np.float64)
n = Y.shape[0]
units, intok, kmax = np.zeros(n), np.zeros(n, bool), np.zeros(n)
for s in range(n):
    v = np.unique(Y[s])
    nz = np.abs(v[v != 0])
    u = nz.min() if len(nz) else np.nan
    k = Y[s] / u
    units[s] = u
    intok[s] = np.all(np.abs(k - np.round(k)) < 2e-3)
    kmax[s] = np.abs(k).max()
res = {"n_seq": n, "frac_seq_all_values_integer_multiple_of_unit(both targets)": float(intok.mean())}
uc = Counter(np.round(units, 5))
res["n_distinct_units"] = len(uc)
res["unit_counts_top30"] = {str(k): v for k, v in uc.most_common(30)}
res["unit_quantiles"] = [float(x) for x in np.quantile(units, [0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1])]
print("units", len(uc), uc.most_common(20), flush=True)
K = np.round(Y / units[:, None, None]).astype(np.int64)
k0, k1 = K[:, :, 0], K[:, :, 1]
res["k0_value_counts_top25"] = {str(k): float(v / k0.size) for k, v in Counter(k0[:, ::3].ravel().tolist()).most_common(25)}
res["k1_value_counts_top25"] = {str(k): float(v / k1.size * 3) for k, v in Counter(k1[:, ::3].ravel().tolist()).most_common(25)}
res["k0_value_counts_top25"] = {k: v * 3 for k, v in res["k0_value_counts_top25"].items()}
pairs = Counter(zip(k0[:, ::5].ravel().tolist(), k1[:, ::5].ravel().tolist()))
tot = sum(pairs.values())
res["joint_k0_k1_top30"] = {f"{a},{b}": v / tot for (a, b), v in pairs.most_common(30)}
ssum = (k0 + k1)[:, ::3].ravel()
res["k0_plus_k1_counts_top15"] = {str(k): v / ssum.size for k, v in Counter(ssum.tolist()).most_common(15)}
res["k0_plus_k1_max"] = int((k0 + k1).max()); res["k0_plus_k1_min"] = int((k0 + k1).min())
res["frac_k0_plus_k1_le0"] = float(np.mean(k0 + k1 <= 0))
# magnitude of step-to-step changes in k
dk = np.diff(k0, axis=1)
nzd = dk[dk != 0]
res["k0_change_size_counts_top10"] = {str(k): v / nzd.size for k, v in Counter(nzd[::7].tolist()).most_common(10)}
# run lengths of constant t0
ch = np.diff(k0, axis=1) != 0
nrun = ch.sum(1) + 1
res["t0_mean_run_length_q"] = [float(x) for x in np.quantile(k0.shape[1] / nrun, [.05, .25, .5, .75, .95])]
# unit vs per-seq std of t and std of k
sd = Y[:, :, 0].std(1)
res["corr_unit_vs_seq_std_t0"] = float(np.corrcoef(units, sd)[0, 1])
res["per_seq_std_k0_q"] = [float(x) for x in np.quantile(k0.std(1), [.05, .25, .5, .75, .95])]
# per unit-group summary for the most common units
grp = {}
for u, c in uc.most_common(12):
    m = np.abs(np.round(units, 5) - u) < 1e-9
    kk = k0[m]
    grp[str(u)] = {"n_seq": int(c), "t_std": float(Y[m, :, 0].std()), "t_mean": float(Y[m, :, 0].mean()),
                   "k_mean": float(kk.mean()), "k_median": float(np.median(kk[:, ::7])), "frac_k0_zero": float(np.mean(kk == 0)),
                   "frac_k_eq_-1": float(np.mean(kk == -1)), "frac_abs_t_gt2": float(np.mean(np.abs(Y[m, :, 0]) > 2)),
                   "acf100_t0": float(np.mean([np.corrcoef(Y[s, 100:, 0], Y[s, :-100, 0])[0, 1] for s in np.where(m)[0][:200] if Y[s, :, 0].std() > 0]))}
res["by_unit"] = grp
os.makedirs(OUT, exist_ok=True)
np.save(f"{OUT}/train_units.npy", units)
json.dump(res, open(f"{OUT}/target_units.json", "w"), indent=1)
print(json.dumps(res, indent=1)); print("elapsed", time.time() - t_)
