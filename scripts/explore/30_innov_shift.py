"""Is the sig-4 innovation pathway out of distribution on vault? (accumulation pass; features + predictions only)

For each sequence of search (all 1070), vault (all 1873) and a random train sample (600, not internal-val):
  - innovations e = clip((x - phi*prev - c) * inv_sigma, +-5) and the 3 event bits, exactly as in
    runs/xo-gm1-sig4-1/submission/solution.py (constants from its input_constants.json; e = bits = 0 at step 0);
  - per-column accumulators on required rows (steps 99..19999): sums / squares / lag-1 products of e, clip
    counts, e on unchanged (x_t == x_{t-1}) vs changed rows, x moments, 0.1-wide histograms of x and e;
  - per-sequence summary of steps 0..1999 (mean, std, change rate; 336) for a unit-group classifier;
  - for search/vault: Gram matrices of [1, model predictions] per target, per row bin (i0-price-change count
    over the last 1000 steps; number of clipped e columns), and weighted by a mask (vault: official mask under
    D4, analysis only; search: g_A soft weight and the frozen emulated mask v2);
  - |e_j| vs squared prediction-delta co-moments (innovation delta xo_s2 - gm1_s2, seed delta gm1_s0 - gm1_s2);
  - a row sample (every 50th required row) of [x, e, bits, activity] for train and vault.
No labels are read. Output: $WF_RUN_DIR/innov_shift_acc.npz (one file).
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np

REPO = os.environ.get("WF_REPO", ".")
D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
t_ = time.time()
K = json.load(open(f"{REPO}/runs/xo-gm1-sig4-1/submission/input_constants.json"))
PHI = np.asarray(K["phi"], np.float32); C = np.asarray(K["c"], np.float32)
INV = np.asarray(K["inv_sigma"], np.float32); EC = np.float32(K["e_clip"])
GROUPS = [tuple(g) for g in K["event_groups"]]
MODELS = ["baseline-gru-v2-s0", "baseline-gru-v2-s1", "baseline-gru-v2-s2",
          "rev-gm1-s0", "rev-gm1-s1", "cons-gm1-1",
          "rev-xo-s0", "rev-xo-s1", "xo-gm1-sig4-1",
          "cons-sig4-1", "cons-ep6-1", "cons-ep6-2"]
MI = {m: j for j, m in enumerate(MODELS)}
NF, NB, W0 = 112, 105, 99
ACT_E = np.array([0, 50, 100, 200, 400])
NCL_E = np.array([0, 1, 2, 4, 8])
COLOFF = (np.arange(NF) * NB)[None]

_X = {}; _P = {}; _W = {}


def get(split):
    if split not in _X:
        _X[split] = np.load(f"{D}/{split}_X.npy", mmap_mode="r")
        if split != "train":
            _P[split] = [np.load(f"{REPO}/runs/{m}/preds/{split}.npy", mmap_mode="r") for m in MODELS]
            if split == "vault":
                _W[split] = [np.load(f"{D}/vault_mask.npy", mmap_mode="r")]
            else:
                z = np.load(f"{REPO}/eval/search_mask_emulated_v2.npz")
                _W[split] = [np.load(f"{OUT}/search_mask_candidate_p.npy", mmap_mode="r"), z["packed"]]
    return _X[split]


def hist(v):
    b = np.clip(((v + 5.25) * 10).astype(np.int32), 0, NB - 1) + COLOFF
    return np.bincount(b.ravel(), minlength=NF * NB).reshape(NF, NB)


def gram(A, sel=None, w=None):
    if sel is not None:
        A = A[sel]
        w = None if w is None else w[sel]
    if w is None:
        return A.T @ A
    return (A * w[:, None]).T @ A


def one(arg):
    split, i, rows = arg
    X = get(split)
    x = np.array(X[i], dtype=np.float32)
    prev = np.vstack([np.zeros((1, NF), np.float32), x[:-1]])
    t = x - PHI * prev
    t -= C
    t *= INV
    e = np.clip(t, -EC, EC); e[0] = 0
    bits = np.stack([np.any(x[:, a:b] != prev[:, a:b], 1) for a, b in GROUPS], 1).astype(np.float32); bits[0] = 0
    er, xr = e[W0:].astype(np.float64), x[W0:].astype(np.float64)
    ch = (x != prev)[W0:]
    clip = np.abs(e[W0:]) >= EC
    o = {"n": len(er), "e_s": er.sum(0), "e_q": (er * er).sum(0), "e_l1": (er[1:] * er[:-1]).sum(0),
         "e_clip": clip.sum(0), "e_clip_hi": (e[W0:] >= EC).sum(0),
         "n_ch": ch.sum(0), "e_ch_s": (er * ch).sum(0), "e_ch_q": (er * er * ch).sum(0),
         "x_s": xr.sum(0), "x_q": (xr * xr).sum(0), "x_l1": (xr[1:] * xr[:-1]).sum(0),
         "h_x": hist(x[W0:]).astype(np.int32), "h_e": hist(e[W0:]).astype(np.int32), "bits": bits[W0:].sum(0),
         "summ": np.concatenate([x[:2000].mean(0), x[:2000].std(0), (x[1:2000] != x[:1999]).mean(0)])}
    cs = np.cumsum(bits[:, 0]); act = (cs - np.concatenate([np.zeros(1000), cs[:-1000]]))[W0:]
    ab = np.searchsorted(ACT_E, act, side="right") - 1
    ncl = clip.sum(1); nb = np.searchsorted(NCL_E, ncl, side="right") - 1
    o["act_hist"] = np.bincount(ab, minlength=5); o["ncl_hist"] = np.bincount(nb, minlength=5)
    if split != "train":
        P = np.stack([np.asarray(p[i, W0:], dtype=np.float64) for p in _P[split]], 0)  # M, L, 2
        ws = []
        for wa in _W[split]:
            if wa.dtype == np.uint8:
                ws.append(np.unpackbits(wa[i])[:20000][W0:].astype(np.float64))
            else:
                ws.append(np.asarray(wa[i, W0:], dtype=np.float64))
        G_act = np.zeros((5, 2, len(MODELS) + 1, len(MODELS) + 1)); G_ncl = np.zeros_like(G_act)
        G_w = np.zeros((len(ws), 2, len(MODELS) + 1, len(MODELS) + 1)); G_all = np.zeros((2, len(MODELS) + 1, len(MODELS) + 1))
        co = {}
        for k in range(2):
            A = np.hstack([np.ones((P.shape[1], 1)), P[:, :, k].T])
            G_all[k] = gram(A)
            for b in range(5):
                if (ab == b).any():
                    G_act[b, k] = gram(A, ab == b)
                if (nb == b).any():
                    G_ncl[b, k] = gram(A, nb == b)
            for j, w in enumerate(ws):
                G_w[j, k] = gram(A, None, w)
        ae = np.abs(er)
        for nm, (a, b) in {"inn": ("xo-gm1-sig4-1", "cons-gm1-1"), "seed": ("rev-gm1-s0", "cons-gm1-1")}.items():
            d2 = ((P[MI[a]] - P[MI[b]]) ** 2).mean(1)
            co[nm] = np.stack([np.full(NF, d2.sum()), np.full(NF, (d2 * d2).sum()), ae.sum(0), (ae * ae).sum(0),
                               (ae * d2[:, None]).sum(0)])
        o.update(G_all=G_all, G_act=G_act, G_ncl=G_ncl, G_w=G_w, co_inn=co["inn"], co_seed=co["seed"])
    if rows:
        r = np.arange(W0, 20000, 50)
        o["rows"] = np.hstack([x[r], e[r], bits[r], act[r - W0, None].astype(np.float32)]).astype(np.float32)
    return o


def stack(outs, key):
    return np.stack([o[key] for o in outs])


if __name__ == "__main__":
    folds = np.load(f"{D}/train_folds.npy")
    val = np.where(folds == 0)[0][:256]
    pool_tr = np.setdiff1d(np.arange(len(folds)), val)
    tr = np.sort(np.random.default_rng(30).choice(pool_tr, 600, replace=False))
    vrows = set(np.sort(np.random.default_rng(31).permutation(1873)[:600]).tolist())
    jobs = {"train": [("train", int(i), True) for i in tr],
            "search": [("search", i, False) for i in range(1070)],
            "vault": [("vault", i, i in vrows) for i in range(1873)]}
    res = {"train_idx": tr, "vault_rows_idx": np.array(sorted(vrows)), "models": np.array(MODELS)}
    NQ = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if NQ:
        jobs = {k: v[:NQ] for k, v in jobs.items()}
    for split, jb in jobs.items():
        with Pool(4) as p:
            outs = p.map(one, jb, chunksize=4)
        print(split, "done", round(time.time() - t_), flush=True)
        rws = [o.pop("rows") for o in outs if "rows" in o]
        if rws:
            res[f"{split}_rows"] = np.concatenate(rws)
        for key in outs[0]:
            res[f"{split}_{key}"] = stack(outs, key)
        del outs
    np.savez(f"{OUT}/innov_shift_acc{'_quick' if NQ else ''}.npz", **res)
    print("saved", round(time.time() - t_), flush=True)
