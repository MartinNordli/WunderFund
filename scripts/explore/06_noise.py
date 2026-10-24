"""Sampling noise of the metric for a simple causal reference predictor on train-split sequences.

Reference predictor: ridge on causal features [x_s, x_s - x_{s-10}, x_s - x_{s-99}] (336 features),
fit on 300 sequences from the other 4 folds (row stride 10), applied to every sequence of the held-out
fold (all required rows, steps >= 99). A smaller variant (current row only, 112 features) gives a
second predictor for paired-difference noise. Uses frozen eval/metric.py helpers.
Outputs runs/explore/noise.json.
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np

REPO = os.environ.get("WF_REPO", ".")
sys.path.insert(0, REPO)
from eval.metric import seq_stats, score_from_stats, bootstrap_counts  # noqa: E402

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/explore")
t_ = time.time()
folds = np.load(f"{D}/train_folds.npy")
NFIT = 300


def feats(x):
    x = x.astype(np.float32)
    l10 = np.vstack([np.repeat(x[:1], 10, 0), x[:-10]])
    l99 = np.vstack([np.repeat(x[:1], 99, 0), x[:-99]])
    return np.hstack([x, x - l10, x - l99])


def load_fit_rows(i):
    X = np.load(f"{D}/train_X.npy", mmap_mode="r"); Y = np.load(f"{D}/train_y.npy", mmap_mode="r")
    F = feats(np.asarray(X[i]))[99::10]
    return F, np.asarray(Y[i, 99::10], dtype=np.float64)


W = {}


def predict_seq(i):
    X = np.load(f"{D}/train_X.npy", mmap_mode="r"); Y = np.load(f"{D}/train_y.npy", mmap_mode="r")
    F = feats(np.asarray(X[i]))[99:].astype(np.float64)
    y = np.asarray(Y[i, 99:], dtype=np.float32)
    pa = (F @ W["a"][:-1] + W["a"][-1]).astype(np.float32)
    pb = (F[:, :112] @ W["b"][:-1] + W["b"][-1]).astype(np.float32)
    return y, pa, pb


def init(wa, wb):
    W["a"], W["b"] = wa, wb


res = {"reference": "ridge(alpha=1e3 scaled) on [x, x-x[-10], x-x[-99]] (a) and on x only (b)", "folds": {}}
allstats = {}
rng = np.random.default_rng(6)
for f in range(5):
    others = np.where(folds != f)[0]
    fit_idx = np.sort(rng.choice(others, NFIT, replace=False))
    with Pool(4) as p:
        parts = p.map(load_fit_rows, fit_idx, chunksize=4)
    F = np.vstack([a for a, _ in parts]).astype(np.float64); Yf = np.vstack([b for _, b in parts])
    mu, sd = F.mean(0), F.std(0) + 1e-6
    Fs = (F - mu) / sd
    lam = 1e-2 * len(Fs)
    def solve(Fm):
        A = np.c_[Fm, np.ones(len(Fm))]
        R = lam * np.eye(A.shape[1]); R[-1, -1] = 0
        return np.linalg.solve(A.T @ A + R, A.T @ Yf)
    ba = solve(Fs); bb = solve(Fs[:, :112])
    # fold the standardisation into the weights: p = ((F-mu)/sd) @ b + c
    wa = np.vstack([ba[:-1] / sd[:, None], ba[-1] - (mu / sd) @ ba[:-1]])
    wb = np.vstack([bb[:-1] / sd[:112, None], bb[-1] - (mu[:112] / sd[:112]) @ bb[:-1]])
    te = np.where(folds == f)[0]
    with Pool(4, initializer=init, initargs=(wa, wb)) as p:
        out = p.map(predict_seq, te, chunksize=8)
    n = len(te); L = out[0][0].shape[0]
    ya = np.vstack([o[0] for o in out]); pa = np.vstack([o[1] for o in out]); pb = np.vstack([o[2] for o in out])
    si = np.repeat(np.arange(n), L); m = np.ones(len(ya), bool)
    sa, ref = seq_stats(ya, pa, m, si, n)
    sb, _ = seq_stats(ya, pb, m, si, n)
    # predictor b needs its own reference shift for exact stats; recompute with own ref
    sb, _ = seq_stats(ya, pb, m, si, n)
    rho_a, Sa = score_from_stats(sa); rho_b, Sb = score_from_stats(sb)
    res["folds"][str(f)] = {"n_seq": int(n), "score_a": Sa, "score_b": Sb, "rho_a": [float(v) for v in rho_a]}
    allstats[f] = (sa, sb)
    print("fold", f, n, Sa, Sb, time.time() - t_, flush=True)
    if f == 0:
        # SE at n=1061: draw 1061 sequences with replacement from the fold pool
        r2 = np.random.default_rng(0)
        cnt = np.zeros((2000, n))
        for b in range(2000):
            cnt[b] = np.bincount(r2.integers(0, n, 1061), minlength=n)
        _, bsa = score_from_stats(sa, cnt); _, bsb = score_from_stats(sb, cnt)
        res["se_at_1061_a"] = float(bsa.std(ddof=1)); res["se_at_1061_b"] = float(bsb.std(ddof=1))
        res["se_at_1061_diff_a_minus_b_paired"] = float((bsa - bsb).std(ddof=1))
        res["mean_diff_a_minus_b"] = float(Sa - Sb)
        cfull = bootstrap_counts(n, 2000, 1)
        _, bfa = score_from_stats(sa, cfull)
        res["se_at_full_fold_a"] = float(bfa.std(ddof=1)); res["n_full_fold"] = int(n)
        # disjoint subsets of 1061 within fold pool aren't possible twice; use 2 halves of ~n/2 instead
        perm = r2.permutation(n); h = n // 2
        _, s1 = score_from_stats(sa[perm[:h]]); _, s2 = score_from_stats(sa[perm[h:2 * h]])
        res["disjoint_halves_scores_a"] = [s1, s2]; res["half_size"] = int(h)
        # per-sequence contribution heterogeneity: share of total weight from top 10% sequences
        Wt = sa[:, 0, 0]
        res["weight_share_top10pct_seqs_t0"] = float(np.sort(Wt)[::-1][: n // 10].sum() / Wt.sum())
sc = np.array([res["folds"][str(f)]["score_a"] for f in range(5)])
res["fold_scores_a_mean"] = float(sc.mean()); res["fold_scores_a_std"] = float(sc.std(ddof=1))
res["cv_se_of_mean_a"] = float(sc.std(ddof=1) / np.sqrt(5))
# bootstrap SE of the 5-fold pooled score (all ~9546 sequences)
S_all = np.concatenate([allstats[f][0] for f in range(5)])
cnt = bootstrap_counts(len(S_all), 1000, 2)
_, bs = score_from_stats(S_all, cnt)
res["se_pooled_all_train_a"] = float(bs.std(ddof=1)); res["n_pooled"] = int(len(S_all))
json.dump(res, open(f"{OUT}/noise.json", "w"), indent=1)
print(json.dumps(res, indent=1)); print("elapsed", time.time() - t_)
