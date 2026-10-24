"""Are sequences consecutive cuts of continuous streams? (14_audit.py: 87% of last rows have a near-identical
first row in another sequence.) Reads only rows 0-1 and 19998-19999 of every sequence (all splits) plus
train labels at those rows.

 - nearest first-row (L1 over 112 features) for each last row, distance ratio to the within-sequence lag-1
   distance at the end of the sequence; mutual-uniqueness (is the match a clear winner?);
 - split combination of matched pairs (train->train, train->vault, vault->search, ...);
 - unit-group agreement of matched train pairs and target continuity (t at A's step 19999 vs B's step 0)
   vs random pairs;
 - chain lengths when following matches.
DIAGNOSTIC ONLY: joining sequences at inference is forbidden by the rules.
Outputs $WF_RUN_DIR/adjacency.json and adjacency_pairs.npy.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
REPO = os.environ.get("WF_REPO", ".")
t_ = time.time()
SPL = {"train": 9546, "search": 1061, "vault": 1873}


def one(args):
    s, i = args
    X = np.load(f"{D}/{s}_X.npy", mmap_mode="r")
    a = np.asarray(X[i, 0:2]); b = np.asarray(X[i, 19998:20000])
    return a, b


if __name__ == "__main__":
    jobs = [(s, i) for s, n in SPL.items() for i in range(n)]
    with Pool(4) as p:
        outs = p.map(one, jobs, chunksize=64)
    print("read", time.time() - t_, flush=True)
    first = np.stack([o[0][0] for o in outs]).astype(np.float64); last = np.stack([o[1][1] for o in outs]).astype(np.float64)
    lag_end = np.abs(np.stack([o[1][1] - o[1][0] for o in outs])).sum(1)
    lag_start = np.abs(np.stack([o[0][1] - o[0][0] for o in outs])).sum(1)
    N = len(jobs)
    nn = np.zeros(N); arg = np.zeros(N, int); second = np.zeros(N)
    for s in range(0, N, 64):
        dd = np.abs(last[s:s + 64, None, :] - first[None]).sum(-1)
        for r in range(dd.shape[0]):
            dd[r, s + r] = np.inf
        srt = np.sort(dd, 1)
        nn[s:s + 64] = srt[:, 0]; second[s:s + 64] = srt[:, 1]; arg[s:s + 64] = dd.argmin(1)
    split = np.array([s for s, _ in jobs])
    typical = np.median(np.r_[lag_end, lag_start])
    good = (nn < 2 * typical) & (second > 3 * nn)
    res = {"n_seq": N, "median_lag1_L1": float(typical), "frac_match_lt2x_typical_and_clear_winner": float(good.mean()),
           "nn_dist_quantiles": [float(v) for v in np.quantile(nn, [0.1, 0.25, 0.5, 0.75, 0.9])],
           "second_over_first_median": float(np.median(second / np.maximum(nn, 1e-9)))}
    # injectivity: how many distinct successors among good matches
    tg = arg[good]
    res["good_matches"] = int(good.sum()); res["distinct_successors"] = int(len(np.unique(tg)))
    combos = {}
    for a, b in zip(split[good], split[tg]):
        combos[f"{a}->{b}"] = combos.get(f"{a}->{b}", 0) + 1
    res["split_combos_of_good_matches"] = combos
    # expected under random assignment of successors (proportional to split size)
    frac = {s: n / N for s, n in SPL.items()}
    res["expected_combos_if_random"] = {f"{a}->{b}": round(float((split[good] == a).sum() * frac[b]), 1) for a in SPL for b in SPL}
    # chains
    succ = -np.ones(N, int); succ[np.where(good)[0]] = tg
    has_pred = np.zeros(N, bool); has_pred[tg] = True
    lens = []
    for st in np.where(~has_pred)[0]:
        l, cur, seen = 1, st, set([st])
        while succ[cur] >= 0 and succ[cur] not in seen:
            cur = succ[cur]; seen.add(cur); l += 1
        lens.append(l)
    lens = np.array(lens)
    res["n_chains"] = int(len(lens)); res["chain_len_quantiles"] = [float(v) for v in np.quantile(lens, [0.5, 0.9, 0.99, 1])]
    res["chain_len_max"] = int(lens.max())
    # train labels: unit agreement and target continuity
    units = np.load(f"{REPO}/runs/explore/train_units.npy")
    Y = np.load(f"{D}/train_y.npy", mmap_mode="r")
    tr = np.where(good & (split == "train"))[0]
    tr = tr[split[arg[tr]] == "train"]
    ia = np.array([jobs[j][1] for j in tr]); ib = np.array([jobs[arg[j]][1] for j in tr])
    res["train_pairs"] = int(len(ia))
    res["unit_agreement_matched"] = float(np.mean(np.round(units[ia], 5) == np.round(units[ib], 5)))
    rp = np.random.default_rng(18).permutation(ib)
    res["unit_agreement_random"] = float(np.mean(np.round(units[ia], 5) == np.round(units[rp], 5)))
    yl = np.array([np.asarray(Y[i, 19999], dtype=np.float64) for i in ia])
    yf = np.array([np.asarray(Y[i, 0], dtype=np.float64) for i in ib])
    yr = np.array([np.asarray(Y[i, 0], dtype=np.float64) for i in rp])
    res["t0_last_A_eq_first_B_matched"] = float(np.mean(yl[:, 0] == yf[:, 0]))
    res["t0_last_A_eq_first_B_random"] = float(np.mean(yl[:, 0] == yr[:, 0]))
    res["corr_t0_last_A_first_B_matched"] = float(np.corrcoef(yl[:, 0], yf[:, 0])[0, 1])
    res["corr_t0_last_A_first_B_random"] = float(np.corrcoef(yl[:, 0], yr[:, 0])[0, 1])
    np.save(f"{OUT}/adjacency_pairs.npy", np.stack([np.arange(N), arg, good.astype(int)], 1))
    json.dump(res, open(f"{OUT}/adjacency.json", "w"), indent=1)
    print(json.dumps(res, indent=1)); print("elapsed", time.time() - t_)
