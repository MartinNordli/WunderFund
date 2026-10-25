"""split_v2, step 1 (features only, no labels): link sequences into temporal chains (insight I-11).

A link A->B means A's last row is (nearly) B's first row. Raw L1 does not separate true links from chance
(cross-period null median ratio 2.0, min 0.7), so the link score is n_eq = the number of the 112 features
that are exactly equal between A's last row and B's first row (NaN == NaN counts as equal). For every last
row we keep the K first rows with the highest n_eq, plus their L1 ratio r = dist / median lag-1 L1.
Positive reference: n_eq of within-sequence lag-1 steps (rows 0->1 and 19998->19999).
Vault sequences are included as a null: the vault is a separate period with no true links to train.parquet
sequences, so vault<->train.parquet best matches show where chance matches start.

Outputs $WF_RUN_DIR/neighbours.npz (seq_ix, split, top-K successor index, n_eq and ratio, i0-price
equality) and $WF_RUN_DIR/chains_stats.json (component statistics for a grid of n_eq thresholds).
Run: bin/launch split-v2 none train python scripts/split_v2_chains.py
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/split-v2")
SPL = {"train": 9546, "search": 1061, "vault": 1873}
K = 8


def one(args):
    s, i = args
    X = np.load(f"{D}/{s}_X.npy", mmap_mode="r")
    return np.asarray(X[i, 0:2]), np.asarray(X[i, 19998:20000])


def components(n, edges):
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(n)])


def eq(a, b):
    return ((a == b) | (np.isnan(a) & np.isnan(b))).sum(-1)


if __name__ == "__main__":
    t_ = time.time()
    jobs = [(s, i) for s, n in SPL.items() for i in range(n)]
    with Pool(int(os.environ.get("WF_WORKERS", 4))) as p:
        outs = p.map(one, jobs, chunksize=64)
    print("read", round(time.time() - t_), "s", flush=True)
    raw = lambda j, r: np.stack([o[j][r] for o in outs]).astype(np.float64)
    F0, F1, L0, L1 = raw(0, 0), raw(0, 1), raw(1, 0), raw(1, 1)
    f0, f1, l0, l1 = (np.nan_to_num(a) for a in (F0, F1, L0, L1))
    typical = float(np.median(np.r_[np.abs(l1 - l0).sum(1), np.abs(f1 - f0).sum(1)]))
    pos = np.r_[eq(L0, L1), eq(F0, F1)]
    N = len(jobs)
    # rarity weights: w_f = -log P(feature f matches by chance), from 20 random derangements of last->first
    rng = np.random.default_rng(2)
    pm = np.mean([((L1 == F0[q]) | (np.isnan(L1) & np.isnan(F0[q]))).mean(0)
                  for q in (np.roll(rng.permutation(N), 1 + r) for r in range(20))], 0)
    w = -np.log(np.clip(pm, 1e-4, 1))
    pos_s = np.r_[(((L0 == L1) | (np.isnan(L0) & np.isnan(L1))) * w).sum(1),
                  (((F0 == F1) | (np.isnan(F0) & np.isnan(F1))) * w).sum(1)]
    nb = np.zeros((N, K), np.int64); ne = np.zeros((N, K), np.int64); rr = np.zeros((N, K)); sc = np.zeros((N, K))
    for s in range(0, N, 128):
        m = (L1[s:s + 128, None, :] == F0[None]) | (np.isnan(L1[s:s + 128, None, :]) & np.isnan(F0[None]))
        S = (m * w).sum(-1); e = m.sum(-1)
        S[np.arange(S.shape[0]), s + np.arange(S.shape[0])] = -1
        idx = np.argsort(-S, 1, kind="stable")[:, :K]
        nb[s:s + 128] = idx; sc[s:s + 128] = np.take_along_axis(S, idx, 1); ne[s:s + 128] = np.take_along_axis(e, idx, 1)
        rr[s:s + 128] = np.abs(l1[s:s + 128, None, :] - f0[idx]).sum(-1) / typical
    price_eq = np.all(l1[:, None, :22] == f0[nb][:, :, :22], -1)
    split = np.array([s for s, _ in jobs])
    seq_ix = np.concatenate([np.load(f"{D}/{s}_ids.npy") for s in SPL])
    np.savez(f"{OUT}/neighbours.npz", seq_ix=seq_ix, split=split, nb=nb, score=sc, n_eq=ne, ratio=rr,
             price_eq=price_eq, typical=typical, pos_n_eq=pos, pos_score=pos_s, w=w)

    tp = np.isin(split, ["train", "search"]); va = split == "vault"
    res = {"typical_lag1_L1": typical, "w_total": float(w.sum()), "w_q_0_.5_1": [float(v) for v in np.quantile(w, [0, .5, 1])]}
    # null: best cross-period score (vault last row -> train.parquet first rows, and back)
    cross = np.r_[[sc[i][tp[nb[i]]].max() if tp[nb[i]].any() else -1 for i in np.where(va)[0]],
                  [sc[i][va[nb[i]]].max() if va[nb[i]].any() else -1 for i in np.where(tp)[0]]]
    cross = cross[cross >= 0]
    qs = [0, .5, .9, .99, .999, 1]
    res["null_cross_period_best_score_q_0_.5_.9_.99_.999_1"] = [round(float(v), 1) for v in np.quantile(cross, qs)]
    res["null_n"] = int(len(cross))
    res["pos_lag1_n_eq_q_0_.001_.01_.05_.5"] = [float(v) for v in np.quantile(pos, [0, .001, .01, .05, .5])]
    res["pos_lag1_score_q_0_.001_.01_.05_.1_.5"] = [round(float(v), 1) for v in np.quantile(pos_s, [0, .001, .01, .05, .1, .5])]
    res["best_score_trainparquet_q_.05_.1_.2_.5"] = [round(float(v), 1) for v in np.quantile(sc[tp, 0], [.05, .1, .2, .5])]
    res["second_score_trainparquet_q_.5_.9_.99_1"] = [round(float(v), 1) for v in np.quantile(sc[tp, 1], [.5, .9, .99, 1])]
    res["best_n_eq_trainparquet_hist"] = np.bincount(ne[tp, 0], minlength=113).tolist()
    res["best_n_eq_vault_hist"] = np.bincount(ne[va, 0], minlength=113).tolist()
    nmax = max(cross.max(), sc[:, 1].max())
    res["best_score_hist_edges"] = np.linspace(0, sc[:, 0].max() + 1, 25).round(1).tolist()
    res["best_score_hist_trainparquet"] = np.histogram(sc[tp, 0], res["best_score_hist_edges"])[0].tolist()
    res["best_score_hist_vault"] = np.histogram(sc[va, 0], res["best_score_hist_edges"])[0].tolist()
    res["null_hist"] = np.histogram(cross, res["best_score_hist_edges"])[0].tolist()
    grid = {}
    for mult in [0.6, 0.8, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0]:
        thr = float(mult * nmax)
        e = [(i, nb[i, k]) for i in range(N) for k in range(K) if sc[i, k] >= thr]
        comp = components(N, e)
        cp = comp[tp]
        u, sizes = np.unique(cp, return_counts=True)
        mixed = sum(1 for c in np.unique(comp[va]) if tp[comp == c].any())
        grid[f"{mult}x_null_max={thr:.1f}"] = {"edges": len(e), "edges_cross_period": int(sum(1 for a, b in e if va[a] != va[b])),
                     "multi_succ": int(len(e) - len(set(a for a, _ in e))),
                     "multi_pred": int(len(e) - len(set(b for _, b in e))),
                     "frac_trainparquet_linked": float(np.mean(sizes[np.searchsorted(u, cp)] > 1)),
                     "n_comp": int(len(sizes)), "max_comp": int(sizes.max()),
                     "comp_size_q_.5_.9_.99": [float(v) for v in np.quantile(np.repeat(sizes, sizes), [.5, .9, .99])],
                     "vault_comps_touching_trainparquet": int(mixed)}
    res["grid"] = grid
    json.dump(res, open(f"{OUT}/chains_stats.json", "w"), indent=1)
    res["null_max_incl_second_best"] = float(nmax)
    print(json.dumps({k: v for k, v in res.items() if "hist" not in k}, indent=1))
    print("best score hist (train.parquet best | vault best | cross-period null best):")
    E = res["best_score_hist_edges"]
    for j in range(len(E) - 1):
        print(f"  {E[j]:7.1f}-{E[j + 1]:7.1f}: {res['best_score_hist_trainparquet'][j]:6d} | "
              f"{res['best_score_hist_vault'][j]:6d} | {res['null_hist'][j]:6d}")
    print("elapsed", round(time.time() - t_), "s")
