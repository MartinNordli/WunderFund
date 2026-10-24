"""Adversarial validation on per-sequence summary statistics.

Summaries per sequence (all 20,000 steps): per-column mean, std, fraction of steps changed,
plus sentinel (-5.1993) share for a5-a7. Classifiers: LightGBM, 5-fold stratified CV, OOF AUC
with a sequence-bootstrap 95% CI. Pairs: train vs vault (shift), train vs search (null check),
search vs vault. Outputs runs/explore/adversarial.json and runs/explore/seqsum_{split}.npy.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/explore")
N_TRAIN = int(os.environ.get("N_TRAIN", 1873))
t_ = time.time()
names = json.load(open(f"{D}/meta.json"))["features"]


def summ(args):
    split, i = args
    x = np.asarray(np.load(f"{D}/{split}_X.npy", mmap_mode="r")[i], dtype=np.float64)
    ch = (x[1:] != x[:-1]).mean(0)
    sent = (np.abs(x[:, 104:112] + 5.1993) < 1e-3).mean(0)
    return np.concatenate([x.mean(0), x.std(0), ch, sent]).astype(np.float32)


fnames = [f"mean_{n}" for n in names] + [f"std_{n}" for n in names] + [f"chg_{n}" for n in names] + \
         [f"sent_{n}" for n in names[104:]]


def get(split, idx):
    path = f"{OUT}/seqsum_{split}.npy"
    if os.path.exists(path):
        S = np.load(path)
        if len(S) == len(idx):
            return S
    with Pool(4) as p:
        S = np.stack(p.map(summ, [(split, int(i)) for i in idx], chunksize=8))
    np.save(path, S)
    return S


rng = np.random.default_rng(3)
ntr = np.load(f"{D}/train_X.npy", mmap_mode="r").shape[0]
tr_idx = np.sort(rng.choice(ntr, N_TRAIN, replace=False))
np.save(f"{OUT}/seqsum_train_idx.npy", tr_idx)
Str = get("train", tr_idx); print("train", time.time() - t_, flush=True)
Sva = get("vault", np.arange(np.load(f"{D}/vault_X.npy", mmap_mode="r").shape[0])); print("vault", time.time() - t_, flush=True)
Sse = get("search", np.arange(np.load(f"{D}/search_X.npy", mmap_mode="r").shape[0])); print("search", time.time() - t_, flush=True)

import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def adv(A, B, label):
    Xa = np.vstack([A, B]); ya = np.r_[np.zeros(len(A)), np.ones(len(B))]
    oof = np.zeros(len(ya)); imp = np.zeros(Xa.shape[1])
    for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(Xa, ya)):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.5, n_jobs=4, verbose=-1)
        m.fit(Xa[a], ya[a]); oof[b] = m.predict_proba(Xa[b])[:, 1]
        imp += m.booster_.feature_importance("gain")
    auc = roc_auc_score(ya, oof)
    bs = []
    r = np.random.default_rng(0)
    for _ in range(500):
        ii = r.integers(0, len(ya), len(ya))
        if ya[ii].min() != ya[ii].max():
            bs.append(roc_auc_score(ya[ii], oof[ii]))
    top = np.argsort(-imp)[:15]
    # univariate: standardized mean difference per summary feature
    smd = (B.mean(0) - A.mean(0)) / np.sqrt(0.5 * (A.var(0) + B.var(0)) + 1e-12)
    tops = np.argsort(-np.abs(smd))[:15]
    out = {"auc": float(auc), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
           "n_a": len(A), "n_b": len(B),
           "top_gain_features": {fnames[i]: float(imp[i] / imp.sum()) for i in top},
           "top_abs_std_mean_diff": {fnames[i]: float(smd[i]) for i in tops},
           "frac_features_abs_smd_gt_0.1": float(np.mean(np.abs(smd) > 0.1))}
    print(label, out["auc"], out["ci95"], flush=True)
    return out, oof


res = {"n_summary_features": len(fnames)}
res["train_vs_vault"], oof_tv = adv(Str, Sva, "train_vs_vault")
res["train_vs_search_null"], _ = adv(Str[:len(Sse)], Sse, "train_vs_search")
res["search_vs_vault"], _ = adv(Sse, Sva, "search_vs_vault")
# how many vault sequences look clearly unlike train (OOF prob > 0.9)
pv = oof_tv[len(Str):]
res["train_vs_vault"]["frac_vault_oof_gt0.8"] = float(np.mean(pv > 0.8))
res["train_vs_vault"]["frac_train_oof_gt0.8"] = float(np.mean(oof_tv[:len(Str)] > 0.8))
np.save(f"{OUT}/adv_oof_train_vs_vault.npy", oof_tv)
json.dump(res, open(f"{OUT}/adversarial.json", "w"), indent=1)
print(json.dumps(res, indent=1)); print("elapsed", time.time() - t_)
