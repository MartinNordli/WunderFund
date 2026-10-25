"""split_v2, step 2 (features only, no labels): draw search and OOF folds as whole chains.

Reads $WF_RUN_DIR/neighbours.npz from scripts/split_v2_chains.py. Links = top-K successor candidates with
rarity-weighted equality score >= THR (THR sits in the empty band between the cross-period null maximum,
101.5, and the bulk of true links; 0 cross-period edges and 0 branching at 1.0x-1.25x the null max).
Components of train.parquet sequences are shuffled with SEED; whole components go to search until it holds
>= N_SEARCH sequences; the rest become train, and train components are dealt to K folds largest-first, each
to the currently smallest fold.

Leakage checks (independent of the link score): the I-11 strict L1 matches (runs/anomaly/adjacency_pairs.npy,
same row order) counted by split combination for v1 and v2, and v2 cross-fold matches.
Writes $WF_RUN_DIR/split_v2.json (copy to data/splits/ once reviewed) and split_v2_report.json.
Run: bin/launch split-v2 none train python scripts/split_v2_draw.py
"""
import json, os
import numpy as np

OUT = os.environ.get("WF_RUN_DIR", "runs/split-v2")
REPO = os.environ.get("WF_REPO", ".")
THR, SEED, N_SEARCH, K_FOLDS = 120.0, 20261025, 1061, 5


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


def combos(a_lab, b_lab):
    out = {}
    for a, b in zip(a_lab, b_lab):
        k = "<->".join(sorted([str(a), str(b)]))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


if __name__ == "__main__":
    z = np.load(f"{OUT}/neighbours.npz")
    seq_ix, split1, nb, sc = z["seq_ix"], z["split"], z["nb"], z["score"]
    N = len(seq_ix)
    tp = np.isin(split1, ["train", "search"])
    edges = [(i, nb[i, k]) for i in range(N) for k in range(nb.shape[1]) if sc[i, k] >= THR]
    ap = np.load(f"{REPO}/runs/anomaly/adjacency_pairs.npy")
    assert len(ap) == N and np.array_equal(ap[:, 0], np.arange(N))
    g = ap[:, 2] == 1; A, B = ap[g, 0], ap[g, 1]
    n_score_links = len(edges)
    # union with the I-11 strict L1 matches: 227 of them join different score-chains; merging is conservative
    edges += [(a, b) for a, b in zip(A, B) if tp[a] and tp[b]]
    assert all(tp[a] == tp[b] for a, b in edges), "cross-period link"
    comp = components(N, edges)
    # chain id = rank of the component among train.parquet components, by smallest seq_ix (deterministic)
    roots = sorted(set(comp[tp]), key=lambda r: seq_ix[comp == r].min())
    chain = -np.ones(N, np.int64)
    for c, r in enumerate(roots):
        chain[comp == r] = c
    n_chain = len(roots)
    sizes = np.bincount(chain[tp], minlength=n_chain)

    rng = np.random.default_rng(SEED)
    order = rng.permutation(n_chain)
    take, n = [], 0
    for c in order:
        if n >= N_SEARCH:
            break
        take.append(c); n += sizes[c]
    is_search_chain = np.zeros(n_chain, bool); is_search_chain[take] = True
    train_chains = [c for c in order if not is_search_chain[c]]
    fold_of_chain = -np.ones(n_chain, np.int64); fold_n = np.zeros(K_FOLDS, np.int64)
    for c in sorted(train_chains, key=lambda c: (-sizes[c], np.where(order == c)[0][0])):
        f = int(np.argmin(fold_n)); fold_of_chain[c] = f; fold_n[f] += sizes[c]

    idx_tp = np.where(tp)[0]
    s_rows = idx_tp[is_search_chain[chain[idx_tp]]]
    t_rows = idx_tp[~is_search_chain[chain[idx_tp]]]
    s_rows = s_rows[np.argsort(seq_ix[s_rows])]; t_rows = t_rows[np.argsort(seq_ix[t_rows])]
    split2 = split1.copy(); split2[s_rows] = "search"; split2[t_rows] = "train"
    fold2 = -np.ones(N, np.int64); fold2[t_rows] = fold_of_chain[chain[t_rows]]
    vault_ids = seq_ix[split1 == "vault"]

    # leakage checks: the I-11 strict L1 matches by split combination (0 cross-split by construction now),
    # and the next-best score candidates (below THR, i.e. in the chance range) as a residual-risk view
    rep = {"thr": THR, "seed": SEED, "n_score_links": n_score_links, "n_links_union": len(edges),
           "n_chains": n_chain,
           "chain_size_q_.5_.9_.99_max(by seq)": [float(v) for v in np.quantile(np.repeat(sizes, sizes), [.5, .9, .99])] + [int(sizes.max())],
           "singleton_chains": int((sizes == 1).sum()),
           "search_seqs": int(len(s_rows)), "search_chains": int(len(take)), "train_seqs": int(len(t_rows)),
           "fold_sizes": fold_n.tolist(),
           "search_overlap_with_v1_search": int(np.isin(seq_ix[s_rows], seq_ix[split1 == "search"]).sum()),
           "l1_strict_matches": int(g.sum()),
           "l1_strict_split_combos_v1": combos(split1[A], split1[B]),
           "l1_strict_split_combos_v2": combos(split2[A], split2[B])}
    tt = (split2[A] == "train") & (split2[B] == "train")
    rep["l1_strict_train_pairs_cross_fold_v2"] = int((fold2[A[tt]] != fold2[B[tt]]).sum())
    rep["l1_strict_train_pairs_same_fold_v2"] = int((fold2[A[tt]] == fold2[B[tt]]).sum())
    rep["l1_strict_pairs_not_in_same_chain"] = int((chain[A] != chain[B]).sum())
    rep["l1_strict_pairs_total_trainparquet"] = int((tp[A] & tp[B]).sum())
    # best sub-threshold candidate per chain end, among train.parquet: split combination vs random expectation
    has_succ = np.zeros(N, bool); has_succ[[a for a, _ in edges]] = True
    ends = idx_tp[~has_succ[idx_tp]]
    cand = nb[ends, 0]; ok = tp[cand]
    ends, cand = ends[ok], cand[ok]
    rep["chain_end_best_candidate_combos_v2"] = combos(split2[ends], split2[cand])
    fs = len(s_rows) / len(idx_tp)
    rep["chain_end_cross_search_train_expected_if_random"] = round(float(len(ends) * 2 * fs * (1 - fs)), 1)

    out = {"version": 2, "seed": SEED, "link_threshold": THR, "search_target": N_SEARCH, "k_folds": K_FOLDS,
           "train_ids": seq_ix[t_rows].tolist(), "search_ids": seq_ix[s_rows].tolist(),
           "vault_ids": vault_ids.tolist(),
           "train_fold": fold2[t_rows].tolist(), "train_chain": chain[t_rows].tolist(),
           "search_chain": chain[s_rows].tolist(),
           "note": ("search/train = whole temporal chains of train.parquet (insight I-11; links from "
                    "scripts/split_v2_chains.py); folds grouped by chain; vault = official valid (unchanged). "
                    "Bootstrap over search should resample chains (search_chain), not sequences.")}
    json.dump(out, open(f"{OUT}/split_v2.json", "w"))
    json.dump(rep, open(f"{OUT}/split_v2_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))
