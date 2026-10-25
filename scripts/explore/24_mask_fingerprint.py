"""Identify what is_scored selects by matching fingerprints: vault mask (features + baseline-GRU preds, no
vault labels) vs label-defined candidate rules on held-out TRAIN sequences (train labels only).

Held-out set: the 256 train sequences the baseline GRU (runs/baseline-gru-v2-s0) never trained on
(src.main.split_indices: first 256 of fold 0). The GRU is re-run on them (fp32) and saved to
$WF_RUN_DIR/gru_val_preds.npy.

Fingerprint of a row subset (all within-sequence, weighted by #selected rows per sequence):
  - smd112: standardised mean difference (selected - all) of each of the 112 features
  - GRU-pred SMDs: |dir| = |p0-p1|/2, cost = (p0+p1)/2, p0, |p0|
  - lag-1 mask correlation for pairs inside one i0 price epoch / straddling a price change
  - selected share per unit group
Candidate rules: top-9.47% (global threshold) of |d|, |c|, max|t|, |t0|+|t1| (clipped), |t0|, per-sequence
top-9.47% of |d|, and |d| with random thinning. For each, GRU WP on all rows vs on the selected rows.
Outputs $WF_RUN_DIR/mask_fingerprint.json.
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np

REPO = os.environ.get("WF_REPO", ".")
sys.path.insert(0, REPO)
D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
t_ = time.time()
SHARE = 3528273 / 37274573
UL = np.array([0.12543, 0.24133, 0.46854, 0.65687])
GRU = f"{REPO}/runs/baseline-gru-v2-s0"


def wp(y, p):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); w = np.abs(y)
    my = np.sum(w * y) / w.sum(); mp = np.sum(w * p) / w.sum()
    return float(np.sum(w * (y - my) * (p - mp)) / np.sqrt(np.sum(w * (y - my) ** 2) * np.sum(w * (p - mp) ** 2)))


def fingerprint_seq(x, p, m, ep):
    """x [T,112] required rows, p [T,2], m bool [T], ep epoch ids [T] -> dict of sums."""
    n = m.sum()
    out = {"n": int(n), "N": len(m)}
    if n == 0:
        out["smd"] = np.zeros(112); out["psmd"] = np.zeros(4)
    else:
        sd = x.std(0) + 1e-9
        out["smd"] = (x[m].mean(0) - x.mean(0)) / sd
        q = np.stack([np.abs(p[:, 0] - p[:, 1]) / 2, (p[:, 0] + p[:, 1]) / 2, p[:, 0], np.abs(p[:, 0])], 1)
        out["psmd"] = (q[m].mean(0) - q.mean(0)) / (q.std(0) + 1e-9)
    a, b = m[:-1].astype(float), m[1:].astype(float)
    same = ep[1:] == ep[:-1]
    out["lag"] = np.array([[s.sum(), (a * s).sum(), (b * s).sum(), (a * b * s).sum(), (a * a * s).sum(), (b * b * s).sum()] for s in (same, ~same)])
    return out


def corr(s):
    n, sa, sb, sab, saa, sbb = s
    ma, mb = sa / n, sb / n
    return float((sab / n - ma * mb) / np.sqrt((saa / n - ma ** 2) * (sbb / n - mb ** 2)))


def summarise(fps, groups=None):
    w = np.array([f["n"] for f in fps], float)
    r = {"share": round(float(w.sum() / sum(f["N"] for f in fps)), 4)}
    smd = np.einsum("i,ij->j", w, np.stack([f["smd"] for f in fps])) / w.sum()
    ps = np.einsum("i,ij->j", w, np.stack([f["psmd"] for f in fps])) / w.sum()
    L = sum(f["lag"] for f in fps)
    r["gru_smd"] = dict(zip(["absdir", "cost", "p0", "absp0"], ps.round(3).tolist()))
    r["lag1_corr_same_epoch"] = round(corr(L[0]), 3); r["lag1_corr_cross_epoch"] = round(corr(L[1]), 3)
    if groups is not None:
        r["share_by_group"] = {str(UL[g]): round(float(w[groups == g].sum() / sum(f["N"] for f, gg in zip(fps, groups) if gg == g)), 4) for g in range(4)}
    return r, smd


def vault_one(i):
    X = np.load(f"{D}/vault_X.npy", mmap_mode="r"); M = np.load(f"{D}/vault_mask.npy", mmap_mode="r")
    P = np.load(f"{GRU}/preds/vault.npy", mmap_mode="r")
    x = np.asarray(X[i]).astype(np.float64)
    ep = np.cumsum(np.r_[False, np.any(x[1:, 0:22] != x[:-1, 0:22], 1)])[99:]
    return fingerprint_seq(x[99:], np.asarray(P[i, 99:]).astype(np.float64), np.asarray(M[i, 99:]), ep)


if __name__ == "__main__":
    with Pool(4) as pool:
        vf = pool.map(vault_one, range(1873), chunksize=8)
    gv = np.load(f"{OUT}/vault_pred_group.npy")
    res = {"vault_mask": summarise(vf, gv)[0]}
    smd_v = summarise(vf)[1]
    print("vault", res["vault_mask"], time.time() - t_, flush=True)

    # GRU on its held-out train sequences
    import torch
    from src.main import split_indices, load_model
    from src.data import load_split
    from src.train import predict
    cfg = json.load(open(f"{GRU}/config.json"))
    tr = load_split("train")
    _, val = split_indices(cfg, tr["folds"])
    val = np.sort(val)
    pp = f"{OUT}/gru_val_preds.npy"
    if os.path.exists(pp):
        P = np.load(pp)
    else:
        from pathlib import Path
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = load_model(cfg, Path(GRU), device=dev)
        P = predict(model, tr["X"], val, device=dev)
        np.save(pp, P); np.save(f"{OUT}/gru_val_idx.npy", val)
    print("gru preds", P.shape, time.time() - t_, flush=True)
    X = np.asarray(tr["X"][val, 99:]).astype(np.float32)
    Y = np.asarray(tr["y"][val, 99:]).astype(np.float64)
    P = P[:, 99:].astype(np.float64)
    ns, T = Y.shape[:2]
    groups = np.zeros(ns, int)
    for i in range(ns):
        nz = np.abs(Y[i, :, 0][Y[i, :, 0] != 0])
        groups[i] = np.abs(nz.min() - UL).argmin()
    EP = np.stack([np.cumsum(np.r_[False, np.any(X[i, 1:, 0:22] != X[i, :-1, 0:22], 1)]) for i in range(ns)])
    d = np.abs(Y[..., 0] - Y[..., 1]) / 2; c = np.abs(Y[..., 0] + Y[..., 1]) / 2
    Yc = np.clip(Y, -2, 2)
    rng = np.random.default_rng(24)
    stats = {"abs_d": d, "abs_c": c, "max_abs_t": np.abs(Y).max(-1), "sum_abs_clip_t": np.abs(Yc).sum(-1), "abs_t0": np.abs(Y[..., 0]),
             "neg_c": -(Y[..., 0] + Y[..., 1]) / 2}
    rules = {}
    for k, s in stats.items():
        thr = np.quantile(s, 1 - SHARE)
        rules[f"{k}>=q"] = s >= thr
        rules[f"{k}>q"] = s > thr
    sq = np.quantile(d, 1 - SHARE, axis=1, keepdims=True)
    rules["abs_d_top_per_seq"] = d >= sq
    for th_share in (0.2, 0.3):
        thr = np.quantile(d, 1 - th_share)
        rules[f"abs_d_top{int(th_share * 100)}%_thinned_to_share"] = (d >= thr) & (rng.random(d.shape) < SHARE / th_share)
    rules["random"] = rng.random(d.shape) < SHARE
    allwp = [wp(Y[..., j].ravel(), P[..., j].ravel()) for j in range(2)]
    res["gru_val_all_rows_wp"] = round(float(np.mean(allwp)), 4)
    res["rules"] = {}
    for nm, R in rules.items():
        fps = [fingerprint_seq(X[i].astype(np.float64), P[i], R[i], EP[i]) for i in range(ns)]
        r, smd = summarise(fps, groups)
        r["smd_corr_with_vault"] = round(float(np.corrcoef(smd, smd_v)[0, 1]), 3)
        r["gru_wp_on_rule_rows"] = round(float(np.mean([wp(Y[..., j][R], P[..., j][R]) for j in range(2)])), 4)
        r["smd_top"] = sorted([(j, round(float(smd[j]), 3)) for j in range(112)], key=lambda t: -abs(t[1]))[:6]
        res["rules"][nm] = r
        print(nm, r, time.time() - t_, flush=True)
    res["vault_smd_top"] = sorted([(j, round(float(smd_v[j]), 3)) for j in range(112)], key=lambda t: -abs(t[1]))[:10]
    res["train_val_group_counts"] = np.bincount(groups, minlength=4).tolist()
    json.dump(res, open(f"{OUT}/mask_fingerprint.json", "w"), indent=1)
    print("elapsed", time.time() - t_)
