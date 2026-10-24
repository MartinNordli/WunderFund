"""Distribution of the baseline GRU (seed 0) predictions on search vs vault (no labels used).
Outputs runs/explore/baseline_preds.json.
"""
import json, os
import numpy as np

OUT = os.environ.get("WF_RUN_DIR", "runs/explore")
REPO = os.environ.get("WF_REPO", ".")
res = {}
for split in ["search", "vault"]:
    P = np.load(f"{REPO}/runs/baseline-gru-s0/preds/{split}.npy", mmap_mode="r")[:, 99:, :].astype(np.float64)
    r = {"n_seq": int(P.shape[0])}
    for k in range(2):
        p = P[:, :, k]
        r[f"p{k}"] = {"mean": float(p.mean()), "std": float(p.std()),
                      "q": [float(v) for v in np.quantile(p[:, ::20], [.01, .1, .5, .9, .99])],
                      "per_seq_std_q": [float(v) for v in np.quantile(p.std(1), [.1, .5, .9])],
                      "per_seq_mean_q": [float(v) for v in np.quantile(p.mean(1), [.1, .5, .9])],
                      "between_seq_var_share": float(p.mean(1).var() / p.var()),
                      "frac_abs_gt2": float(np.mean(np.abs(p) > 2))}
    r["corr_p0_p1"] = float(np.corrcoef(P[:, ::10, 0].ravel(), P[:, ::10, 1].ravel())[0, 1])
    c = (P[:, :, 0] + P[:, :, 1]) / 2; d = (P[:, :, 0] - P[:, :, 1]) / 2
    r["var_common_over_var_p0"] = float(c.var() / P[:, :, 0].var()); r["var_dir_over_var_p0"] = float(d.var() / P[:, :, 0].var())
    r["acf_p0"] = {str(l): float(np.corrcoef(P[:, l:, 0][:, ::10].ravel(), P[:, :-l, 0][:, ::10].ravel())[0, 1]) for l in [1, 10, 100, 1000]}
    res[split] = r
json.dump(res, open(f"{OUT}/baseline_preds.json", "w"), indent=1)
print(json.dumps(res, indent=1))
