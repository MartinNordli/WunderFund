"""Stage-0 CPU gate for d-6 (sentinel hygiene). Features only for train/vault; train labels for the
256 internal-val seqs. Usage: python runs/cons-d6-1/stage0/stage0.py [part]"""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, ".")
from src.data import load_split, WARMUP
from src.features import E_CLIP

RUN = Path("/cluster/home/martnal/WunderFund/runs/cons-d6-1")
PAR = Path("/cluster/home/martnal/WunderFund/runs/cons-level-1")
SENT = -5.19
names = json.load(open("/cluster/home/martnal/WunderFund/data/dev/meta.json"))["features"]
k = json.load(open(PAR / "submission/input_constants.json"))
phi, c, inv = (np.asarray(k[n], np.float64) for n in ("phi", "c", "inv_sigma"))
out = {}
part = sys.argv[1] if len(sys.argv) > 1 else "all"
tr = load_split("train")
va = load_split("vault")
rng = np.random.default_rng(0)

def sample(X, n):
    return np.sort(rng.choice(len(X), min(n, len(X)), replace=False))

if part in ("all", "feat"):
    # 1. sentinel-bearing columns
    idx_tr = sample(tr["X"], 512)
    idx_va = sample(va["X"], 512)
    for split, X, idx in (("train", tr["X"], idx_tr), ("vault", va["X"], idx_va)):
        cnt = np.zeros(112); mn = np.full(112, np.inf); n = 0
        for i in range(0, len(idx), 32):
            xb = np.asarray(X[idx[i:i + 32]])
            cnt += (xb <= SENT).sum((0, 1)); mn = np.minimum(mn, xb.min((0, 1))); n += xb.shape[0] * xb.shape[1]
        out[f"sentinel_share_{split}"] = {names[j]: round(cnt[j] / n, 4) for j in range(112) if cnt[j] > 0}
        out[f"min_{split}"] = {names[j]: float(mn[j]) for j in range(112) if cnt[j] > 0}
    cols = [j for j in range(112) if out["sentinel_share_train"].get(names[j], 0) > 0.001]
    out["sentinel_cols"] = [names[j] for j in cols]
    print(json.dumps(out, indent=1), flush=True)
    # 2. |e|>2 share from toggles (current constants), and refitted AR(1) on non-sentinel pairs
    for split, X, idx in (("train", tr["X"], idx_tr), ("vault", va["X"], idx_va)):
        st = {names[j]: dict(n=0, big=0, big_tog=0, big_sent_any=0, clip=0, clip_tog=0, tog=0) for j in cols}
        S = np.zeros((len(cols), 5)); npair = np.zeros(len(cols))
        for i in range(0, len(idx), 32):
            xb = np.asarray(X[idx[i:i + 32]], np.float64)[:, :, cols]
            a, b = xb[:, :-1], xb[:, 1:]
            e = np.clip((b - phi[cols] * a - c[cols]) * inv[cols], -E_CLIP, E_CLIP)
            sa, sb = a <= SENT, b <= SENT
            tog = sa != sb
            big = np.abs(e) > 2
            clip = np.abs(e) >= E_CLIP - 1e-6
            for q, j in enumerate(cols):
                d = st[names[j]]
                d["n"] += e[..., q].size; d["big"] += int(big[..., q].sum()); d["big_tog"] += int((big & tog)[..., q].sum())
                d["big_sent_any"] += int((big & (sa | sb))[..., q].sum())
                d["clip"] += int(clip[..., q].sum()); d["clip_tog"] += int((clip & tog)[..., q].sum()); d["tog"] += int(tog[..., q].sum())
                ok = ~(sa | sb)[..., q]
                u, v = a[..., q][ok], b[..., q][ok]
                S[q] += [u.sum(), v.sum(), (u * u).sum(), (u * v).sum(), (v * v).sum()]; npair[q] += ok.sum()
        res = {}
        for q, j in enumerate(cols):
            d = st[names[j]]
            sx, sy, sxx, sxy, syy = S[q] / npair[q]
            vx, vy, cxy = sxx - sx * sx, syy - sy * sy, sxy - sx * sy
            ph = cxy / vx; cc = sy - ph * sx; sig = np.sqrt(max(vy - ph * cxy, 1e-8))
            res[names[j]] = dict(
                share_big_from_toggle=round(d["big_tog"] / max(d["big"], 1), 4),
                share_big_any_sentinel=round(d["big_sent_any"] / max(d["big"], 1), 4),
                share_clip_from_toggle=round(d["clip_tog"] / max(d["clip"], 1), 4),
                frac_big=round(d["big"] / d["n"], 4), frac_clip=round(d["clip"] / d["n"], 5), toggle_rate=round(d["tog"] / d["n"], 4),
                cur_phi=round(phi[j], 4), cur_c=round(c[j], 4), cur_sigma=round(1 / inv[j], 4),
                refit_phi=round(ph, 4), refit_c=round(cc, 4), refit_sigma=round(sig, 4))
        out[f"innov_{split}"] = res
        print(split, json.dumps(res, indent=1), flush=True)
    (RUN / "stage0" / "stage0_feat.json").write_text(json.dumps(out, indent=1))

if part in ("all", "wp", "gpu"):
    import torch
    torch.set_num_threads(8)
    from src.main import split_indices
    from src.train import predict, weighted_pearson_np
    from src import models
    cfg = json.load(open(PAR / "config.json"))
    _, val = split_indices(cfg, tr["folds"])
    val = np.sort(val)
    for tag, RD in (("parent", PAR), ("child", RUN)):
        cfg = json.load(open(RD / "config.json"))
        m = models.get(cfg["model"]).build(cfg)
        m.load_state_dict(torch.load(RD / "ckpt/model.pt", map_location="cpu"))
        p = predict(m.cuda(), tr["X"], val, batch_size=64, device="cuda")
        np.save(RUN / "stage0" / f"{tag}_val_preds_gpu.npy", p)
        y = np.asarray(tr["y"][val])
        X = np.asarray(tr["X"][val][:, :, [109, 111]])
        s = X <= SENT
        tog = np.zeros(s.shape[:2], bool)
        tog[:, 1:] = (s[:, 1:] != s[:, :-1]).any(-1)
        T = tog.shape[1]
        cs = np.concatenate([np.zeros((len(val), 1), int), np.cumsum(tog, 1)], 1)  # cs[:, t] = #toggles in [0, t)
        t = np.arange(T)
        def near(lo, hi):  # any toggle in [t+lo, t+hi]
            a = np.clip(t + lo, 0, T); b = np.clip(t + hi + 1, 0, T)
            return (cs[:, b] - cs[:, a]) > 0
        res = {"val_wp_all": None}
        def wp(sel):
            r = []
            for q in range(2):
                yy, ppp = y[..., q][sel], p[..., q][sel]
                f = np.isfinite(yy)
                r.append(weighted_pearson_np(yy[f], ppp[f]))
            return float(np.mean(r)), r
        base = np.zeros(tog.shape, bool); base[:, WARMUP:] = True
        res["val_wp_all"] = wp(base)
        for nm, (lo, hi) in {"sym5": (-5, 5), "post5": (-5, 0)}.items():
            nr = near(lo, hi)
            a, b = base & nr, base & ~nr
            wa, wb = wp(a), wp(b)
            w = np.abs(np.clip(np.nan_to_num(y), -2, 2)).sum(-1)
            res[nm] = dict(row_share=float(a.sum() / base.sum()), weight_share=float(w[a].sum() / w[base].sum()),
                           wp_near=wa, wp_other=wb, gap=wa[0] - wb[0])
        # per-column toggle split as extra info
        for q, nm in enumerate(("a5", "a7")):
            tq = np.zeros(s.shape[:2], bool); tq[:, 1:] = s[:, 1:, q] != s[:, :-1, q]
            csq = np.concatenate([np.zeros((len(val), 1), int), np.cumsum(tq, 1)], 1)
            a_ = np.clip(t - 5, 0, T); b_ = np.clip(t + 6, 0, T)
            nr = (csq[:, b_] - csq[:, a_]) > 0
            res[f"sym5_{nm}"] = dict(row_share=float((base & nr).sum() / base.sum()), wp_near=wp(base & nr)[0], wp_other=wp(base & ~nr)[0])
            res[f"sentinel_rows_{nm}"] = dict(row_share=float((base & s[..., q]).sum() / base.sum()), wp_sent=wp(base & s[..., q])[0], wp_nonsent=wp(base & ~s[..., q])[0])
        print(json.dumps(res, indent=1), flush=True)
        (RUN / "stage0" / f"stage0_wp_{tag}.json").write_text(json.dumps(res, indent=1))
