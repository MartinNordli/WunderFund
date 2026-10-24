"""Leakage / legality audit (features only for search/vault; labels only for train).

 1. Exact duplicate rows across sequences and splits: 64-bit hash of all 112 float32 values for steps
    0-1999 and 18000-19999 of EVERY sequence (train, search, vault). Counts hashes that occur in >1 sequence.
 2. Adjacency: is the last row of one sequence nearly identical to the first row of another (sequences cut
    from a continuous stream)? Nearest first-row (L1 over 112 features, excluding self) of each last row vs
    the typical within-sequence lag-1 L1 distance.
 3. Sentinel (-5.1993) share of a5/a6/a7 by step bin, train vs vault.
 4. Early causal inference of the unit group: LightGBM 5-fold CV accuracy from summaries (mean, std, change
    rate per column) of steps [0, n) for n in 99, 300, 1000, 3000 on 2000 train sequences.
 5. train_ids (seq_ix) vs unit group (should be unrelated).
Outputs $WF_RUN_DIR/audit.json.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
REPO = os.environ.get("WF_REPO", ".")
t_ = time.time()
SPL = {"train": 9546, "search": 1061, "vault": 1873}
rng = np.random.default_rng(14)
RV = rng.integers(1, 2 ** 63, size=112, dtype=np.uint64) | np.uint64(1)
NS = [99, 300, 1000, 3000]
BINS = [0, 99, 1000, 5000, 10000, 20000]


def rowhash(x):
    u = np.ascontiguousarray(x).view(np.uint32).astype(np.uint64)
    with np.errstate(over="ignore"):
        h = (u * RV[None, :]).sum(1, dtype=np.uint64)
        h ^= (u[:, ::3] * RV[None, ::3]).sum(1, dtype=np.uint64) >> np.uint64(17)
    return h


def one(args):
    split, i = args
    X = np.load(f"{D}/{split}_X.npy", mmap_mode="r")
    a = np.asarray(X[i, :2000]); b = np.asarray(X[i, 18000:])
    h = np.unique(np.r_[rowhash(a), rowhash(b)])
    lag1 = np.abs(np.diff(b[-200:], axis=0)).sum(1)
    sent = np.zeros((len(BINS) - 1, 3))
    xs = None
    if split in ("train", "vault") and i % 10 == 0:
        xs = np.asarray(X[i, :, 109:112])
        for k in range(len(BINS) - 1):
            sent[k] = (np.abs(xs[BINS[k]:BINS[k + 1]] + 5.1993) < 1e-3).mean(0)
    summ = None
    if split == "train":
        x = np.asarray(X[i, :3000], dtype=np.float64)
        summ = []
        for n in NS:
            z = x[:n]
            summ.append(np.r_[z.mean(0), z.std(0), (z[1:] != z[:-1]).mean(0)].astype(np.float32))
    return h, a[0], b[-1], float(np.median(lag1)), sent, summ


if __name__ == "__main__":
    jobs = [(s, i) for s, n in SPL.items() for i in range(n)]
    with Pool(4) as p:
        outs = p.map(one, jobs, chunksize=16)
    print("read", time.time() - t_, flush=True)
    res = {}
    lab = np.concatenate([np.full(len(o[0]), j, np.int32) for j, o in enumerate(outs)])
    H = np.concatenate([o[0] for o in outs])
    order = np.argsort(H, kind="stable"); Hs, Ls = H[order], lab[order]
    dup = np.r_[Hs[1:] == Hs[:-1], False] | np.r_[False, Hs[1:] == Hs[:-1]]
    split_of = np.array([s for s, _ in jobs])
    dl = Ls[dup]; dh = Hs[dup]
    res["n_rows_hashed"] = int(len(H))
    res["n_hashes_in_more_than_one_seq"] = int(len(np.unique(dh)))
    pairs = {}
    if len(dh):
        _, start = np.unique(dh, return_index=True)
        for st, en in zip(start, np.r_[start[1:], len(dh)]):
            ss = sorted(set(split_of[dl[st:en]]))
            pairs["+".join(ss)] = pairs.get("+".join(ss), 0) + 1
        res["n_seqs_involved"] = int(len(np.unique(dl)))
    res["dup_hash_split_combos"] = pairs
    # adjacency
    first = np.stack([o[1] for o in outs]).astype(np.float32); last = np.stack([o[2] for o in outs]).astype(np.float32)
    lag1 = np.array([o[3] for o in outs])
    nn = np.zeros(len(jobs)); arg = np.zeros(len(jobs), int)
    for s in range(0, len(jobs), 64):
        dd = np.abs(last[s:s + 64, None, :] - first[None]).sum(-1)
        for r in range(dd.shape[0]):
            dd[r, s + r] = np.inf
        nn[s:s + 64] = dd.min(1); arg[s:s + 64] = dd.argmin(1)
    ratio = nn / np.maximum(lag1, 1e-6)
    res["adjacency"] = {"median_lag1_L1_within_seq": float(np.median(lag1)),
                        "nn_last_to_first_L1_quantiles": [float(v) for v in np.quantile(nn, [0, 0.01, 0.05, 0.5])],
                        "frac_seqs_nn_ratio_lt_2": float(np.mean(ratio < 2)), "frac_seqs_nn_ratio_lt_5": float(np.mean(ratio < 5)),
                        "frac_nn_exact_price_match": float(np.mean(np.all(last[:, 0:22] == first[arg, 0:22], 1)))}
    # random-pair baseline for price-vector exact match
    rp = rng.permutation(len(jobs))
    res["adjacency"]["frac_random_pair_exact_price_match"] = float(np.mean(np.all(last[:, 0:22] == first[rp, 0:22], 1)))
    # sentinel by step bin
    for sp in ("train", "vault"):
        m = split_of == sp
        S_ = np.mean([o[4] for (o, mm, jb) in zip(outs, m, jobs) if mm and jb[1] % 10 == 0], 0)
        res[f"sentinel_share_by_step_bin_{sp}"] = {f"{BINS[k]}-{BINS[k + 1]}": [round(float(v), 4) for v in S_[k]] for k in range(len(BINS) - 1)}
    print(json.dumps(res, indent=1), flush=True)
    # early unit inference
    import lightgbm as lgb
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    units = np.load(f"{REPO}/runs/explore/train_units.npy")
    UL = np.array([0.12543, 0.24133, 0.46854, 0.65687])
    g = np.abs(np.round(units, 5)[:, None] - UL[None]).argmin(1)
    tr = [j for j, (s, _) in enumerate(jobs) if s == "train"]
    sel = np.sort(rng.choice(len(tr), 2000, replace=False))
    early = {}
    for k, n in enumerate(NS):
        Xs = np.stack([outs[tr[j]][5][k] for j in sel])
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, colsample_bytree=0.5, n_jobs=4, verbose=-1)
        oof = cross_val_predict(clf, Xs, g[sel], cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")
        acc = float(np.mean(oof.argmax(1) == g[sel]))
        conf = np.zeros((4, 4), int)
        np.add.at(conf, (g[sel], oof.argmax(1)), 1)
        early[str(n)] = {"cv_acc": acc, "confusion_true_rows": conf.tolist(), "mean_max_prob": float(oof.max(1).mean())}
        print("early", n, acc, flush=True)
    res["unit_group_from_first_n_steps"] = early
    ids = np.load(f"{D}/train_ids.npy")
    res["corr_train_seqix_vs_unit_group"] = {str(UL[k]): float(np.corrcoef(ids, g == k)[0, 1]) for k in range(4)}
    json.dump(res, open(f"{OUT}/audit.json", "w"), indent=1)
    print(json.dumps(res["unit_group_from_first_n_steps"], indent=1)); print("elapsed", time.time() - t_)
