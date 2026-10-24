"""Target decomposition and what is predictable from the current row.

t0 = u*k0, t1 = u*k1 (u = per-sequence unit, 4 values). Write c = (t0+t1)/2 ("common", mostly
negative: a cost-like part) and d = (t0-t1)/2 ("direction"). Measures:
 - metric (WP) of oracle predictors that know only c or only d (all train sequences);
 - how well c and d are predicted from the CURRENT row only (LightGBM, 160 fit / 80 eval seqs);
 - eta^2 of k0+k1 grouped by each i0 price column value (does a column encode the spread?);
 - whether the unit group is identifiable from per-sequence summaries, and the implied unit mix of
   vault and search.
Outputs runs/explore/decompose.json.
"""
import json, os, time
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/explore")
t_ = time.time()
names = json.load(open(f"{D}/meta.json"))["features"]
Yall = np.load(f"{D}/train_y.npy", mmap_mode="r")
units = np.load(f"{OUT}/train_units.npy")
res = {}

def wp(y, p):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); w = np.abs(y); W = w.sum()
    my, mp = (w * y).sum() / W, (w * p).sum() / W
    return float((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))

# ---- oracle decomposition on every 3rd train sequence (all required rows)
Y = np.asarray(Yall[::3, 99:, :], dtype=np.float64).reshape(-1, 2)
c, d = (Y[:, 0] + Y[:, 1]) / 2, (Y[:, 0] - Y[:, 1]) / 2
res["oracle"] = {
    "var_c_over_var_t0": float(c.var() / Y[:, 0].var()), "var_d_over_var_t0": float(d.var() / Y[:, 0].var()),
    "corr_c_d": float(np.corrcoef(c, d)[0, 1]),
    "wp_t0_pred_c": wp(Y[:, 0], c), "wp_t1_pred_c": wp(Y[:, 1], c),
    "wp_t0_pred_d": wp(Y[:, 0], d), "wp_t1_pred_minus_d": wp(Y[:, 1], -d),
    "frac_c_lt0": float(np.mean(c < 0)), "frac_c_eq0": float(np.mean(c == 0)),
}
print("oracle", res["oracle"], time.time() - t_, flush=True)

# ---- current-row predictability of c and d, and spread-like columns
X = np.load(f"{D}/train_X.npy", mmap_mode="r")
rng = np.random.default_rng(5)
idx = np.sort(rng.choice(X.shape[0], 240, replace=False))
S = np.arange(99, 20000, 5)
x = np.stack([np.asarray(X[i])[S] for i in idx])  # (240, nS, 112)
y = np.stack([np.asarray(Yall[i])[S] for i in idx]).astype(np.float64)
u = units[idx][:, None]
k0, k1 = np.round(y[:, :, 0] / u), np.round(y[:, :, 1] / u)
ksum = k0 + k1
eta = {}
for j in list(range(0, 52)) + list(range(104, 112)):
    v = x[:, :, j].ravel(); t = ksum.ravel()
    if j >= 104:
        v = np.round(v, 1)
    _, inv = np.unique(v, return_inverse=True)
    cnt = np.bincount(inv); m = np.bincount(inv, weights=t) / cnt
    eta[names[j]] = float(np.sum(cnt * (m - t.mean()) ** 2) / np.sum((t - t.mean()) ** 2))
res["eta2_ksum_by_column_value"] = dict(sorted(eta.items(), key=lambda kv: -kv[1])[:20])
# joint: all i0 bid+ask price codes as one key
key = np.unique(x[:, :, 0:22].reshape(-1, 22), axis=0, return_inverse=True)[1].ravel()
t = ksum.ravel(); cnt = np.bincount(key); m = np.bincount(key, weights=t) / cnt
res["eta2_ksum_by_full_i0_price_vector"] = float(np.sum(cnt * (m - t.mean()) ** 2) / np.sum((t - t.mean()) ** 2))
res["n_distinct_i0_price_vectors_in_sample"] = int(len(cnt))
res["ksum_value_share"] = {str(int(a)): float(b) for a, b in zip(*np.unique(ksum, return_counts=True)) if b / ksum.size > 0.005}
res["ksum_value_share"] = {k: v / ksum.size for k, v in res["ksum_value_share"].items()}

import lightgbm as lgb
tr, te = np.arange(160), np.arange(160, 240)
F = x.reshape(len(idx), len(S), 112)
cc, dd = (y[:, :, 0] + y[:, :, 1]) / 2, (y[:, :, 0] - y[:, :, 1]) / 2
pr = {}
for nm, tgt in [("c", cc), ("d", dd), ("t0", y[:, :, 0]), ("t1", y[:, :, 1])]:
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                          subsample=0.7, subsample_freq=1, colsample_bytree=0.7, n_jobs=4, verbose=-1)
    m.fit(F[tr].reshape(-1, 112), tgt[tr].ravel())
    p = m.predict(F[te].reshape(-1, 112))
    pr[nm] = {"pearson": float(np.corrcoef(p, tgt[te].ravel())[0, 1])}
    if nm in ("t0", "t1"):
        pr[nm]["wp"] = wp(tgt[te].ravel(), p)
    if nm == "c":
        pc = p
    if nm == "d":
        pd = p
    imp = m.booster_.feature_importance("gain")
    pr[nm]["top_gain"] = {names[i]: float(imp[i] / imp.sum()) for i in np.argsort(-imp)[:8]}
pr["t0_from_c_and_d_preds_wp"] = wp(y[te][:, :, 0].ravel(), pc + pd)
pr["t0_from_c_pred_only_wp"] = wp(y[te][:, :, 0].ravel(), pc)
pr["t0_from_d_pred_only_wp"] = wp(y[te][:, :, 0].ravel(), pd)
res["current_row_lgbm"] = pr
print("lgbm", json.dumps(pr)[:1500], time.time() - t_, flush=True)

# ---- unit group from per-sequence summaries (from 04_adversarial.py cache)
from sklearn.model_selection import cross_val_predict, StratifiedKFold
Str = np.load(f"{OUT}/seqsum_train.npy"); tri = np.load(f"{OUT}/seqsum_train_idx.npy")
Sva = np.load(f"{OUT}/seqsum_vault.npy"); Sse = np.load(f"{OUT}/seqsum_search.npy")
U = np.round(units[tri], 5); ul = np.unique(U); lab = np.searchsorted(ul, U)
clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, colsample_bytree=0.5, n_jobs=4, verbose=-1)
oof = cross_val_predict(clf, Str, lab, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")
res["unit_group_from_seq_summary"] = {"units": [float(v) for v in ul], "cv_accuracy": float(np.mean(oof.argmax(1) == lab)),
                                      "train_mix": [float(np.mean(lab == i)) for i in range(len(ul))]}
clf.fit(Str, lab)
res["unit_group_from_seq_summary"]["vault_predicted_mix"] = [float(v) for v in np.bincount(clf.predict(Sva), minlength=len(ul)) / len(Sva)]
res["unit_group_from_seq_summary"]["search_predicted_mix"] = [float(v) for v in np.bincount(clf.predict(Sse), minlength=len(ul)) / len(Sse)]
res["unit_group_from_seq_summary"]["search_true_mix_note"] = "search labels sealed; predicted only"
# adversarial probability vs unit group in train
adv = np.load(f"{OUT}/adv_oof_train_vs_vault.npy")[:len(Str)]
res["unit_group_from_seq_summary"]["train_mean_adv_prob_by_unit"] = {str(v): float(adv[lab == i].mean()) for i, v in enumerate(ul)}
print(res["unit_group_from_seq_summary"], flush=True)
json.dump(res, open(f"{OUT}/decompose.json", "w"), indent=1)
print("elapsed", time.time() - t_)
