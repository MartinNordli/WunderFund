"""c-9: post-hoc 2-parameter output map on a trained model's predictions (no retraining).

  c = (p0 + p1) / 2, d = (p0 - p1) / 2
  p0' = s * tanh((c + b d) / s),  p1' = s * tanh((c - b d) / s)

b re-mixes the cost (c) and direction (d) components, s softly compresses the tails; both are shared by
the two targets. Equivalently p' = s * tanh(M p) with M = [[1+b, 1-b], [1-b, 1+b]] / (2 s).
b = 1, s = inf is the identity.

  python -m src.postmap <stage> --config runs/<id>/config.json     stages: valpred | fit | apply | export | all

config["postmap"] = {"parent": "<run id>", "n_folds": 2, "b_grid": [...], "s_mult": [...]}.
Fitting uses TRAIN labels only: the parent's predictions on its 256 internal-val train sequences (the first
val_seqs of fold 0, src.main.split_indices), produced on CPU from the parent checkpoint. The objective is the
all-rows |y|-weighted Pearson (eval/metric.py convention, mean over t0/t1). The g_A soft-mask weight
(runs/anomaly/mask_g_trainval.npy) is reported as a check only and never enters the objective.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .data import WARMUP, load_split

CLIP = 2.0
UNIT_LEVELS = np.array([0.12543, 0.24133, 0.46854, 0.65687])  # per-sequence unit groups (I-14, search_by_unit)


def map_matrix(b, s):
    """M such that p' = s * tanh(p @ M.T); s = None / inf means no compression (then p' = p @ M.T * 1)."""
    M = 0.5 * np.array([[1 + b, 1 - b], [1 - b, 1 + b]], dtype=np.float64)
    return M if s is None or not np.isfinite(s) else M / s


def apply_map(p, b, s, out_dtype=np.float32):
    """p (..., 2) -> mapped (..., 2). Zero rows (warm-up) stay zero."""
    p = np.asarray(p)
    M = map_matrix(b, s).astype(np.float32)
    u = p.astype(np.float32, copy=False) @ M.T
    if s is not None and np.isfinite(s):
        np.tanh(u, out=u)
        u *= np.float32(s)
    return u.astype(out_dtype, copy=False)


# ---------------------------------------------------------------- statistics
class SeqStats:
    """Per-sequence weighted-Pearson sufficient statistics against fixed labels.
    Y (n_seq, L, 2) float32 finite, unclipped; extra: optional (n_seq, L) weight multiplier.
    __call__(P) -> (n_seq, 2, 6) float64 [W, Swy, Swp, Swyy, Swpp, Swyp] with weight |clip y| * extra."""

    def __init__(self, Y, extra=None):
        y = np.clip(Y, -CLIP, CLIP).astype(np.float64)
        self.w = np.abs(y)
        if extra is not None:
            self.w *= extra[..., None]
        self.wy = self.w * y
        self.fixed = np.stack([self.w.sum(1), self.wy.sum(1), (self.wy * y).sum(1)], -1)

    def __call__(self, P):
        p = np.clip(P, -CLIP, CLIP).astype(np.float64)
        wp = self.w * p
        F = self.fixed
        return np.stack([F[..., 0], F[..., 1], wp.sum(1), F[..., 2], (wp * p).sum(1), (self.wy * p).sum(1)], -1)


def score(st):
    """st (..., n_seq, 2, 6) summed over sequences -> mean-over-targets weighted Pearson (...)."""
    W, Sy, Sp, Syy, Spp, Syp = np.moveaxis(st.sum(-3), -1, 0)
    my, mp = Sy / W, Sp / W
    cov = Syp / W - my * mp
    rho = cov / np.sqrt(np.maximum(Syy / W - my * my, 1e-300) * np.maximum(Spp / W - mp * mp, 1e-300))
    return rho.mean(-1)


def boot(st_a, st_b, n_boot=2000, seed=0):
    """Sequence-level paired bootstrap of score(a) - score(b): mean, sd, 95% CI."""
    n = st_a.shape[0]
    cnt = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)
    def sc(st):
        agg = np.einsum("bs,skj->bkj", cnt, st)[:, None]
        return score(agg)
    d = sc(st_a) - sc(st_b)
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "lo": float(lo), "hi": float(hi)}


# ---------------------------------------------------------------- stages
def val_index(cfg):
    folds = load_split("train")["folds"]
    return np.where(folds == 0)[0][: cfg.get("val_seqs", 256)]


def stage_valpred(cfg, run_dir, log):
    """CPU prediction of the parent checkpoint on the internal-val train sequences."""
    import torch
    from .main import load_model
    from .train import predict
    torch.set_num_threads(cfg["postmap"].get("threads", 4))
    parent_dir = run_dir.parent / cfg["postmap"]["parent"]
    model = load_model(cfg, parent_dir, "cpu")
    val = val_index(cfg)
    t0 = time.time()
    p = predict(model, load_split("train")["X"], val, batch_size=32, device="cpu")
    (run_dir / "preds").mkdir(exist_ok=True)
    np.save(run_dir / "preds" / "val_internal.npy", p)
    log(f"valpred {p.shape} in {time.time() - t0:.0f}s")


def load_val(cfg, run_dir):
    val = val_index(cfg)
    Y = np.asarray(load_split("train")["y"][val])[:, WARMUP:].astype(np.float32)
    P = np.load(run_dir / "preds" / "val_internal.npy")[:, WARMUP:]
    assert np.isfinite(Y).all(), "non-finite train labels on supervised rows"
    nz = [np.abs(y[y[:, 0] != 0, 0]) for y in Y]
    grp = np.array([int(np.abs(z.min() - UNIT_LEVELS).argmin()) for z in nz])
    g = None
    gpath = run_dir.parents[0] / "anomaly" / "mask_g_trainval.npy"
    if gpath.exists():
        g = np.load(gpath, mmap_mode="r").reshape(len(val), Y.shape[1], 2)[..., 0].astype(np.float64)
    return Y, P, grp, g


def stage_fit(cfg, run_dir, log):
    pm = cfg["postmap"]
    Y, P, grp, g = load_val(cfg, run_dir)
    n = len(Y)
    sd = float(np.sqrt(np.mean(P.astype(np.float64) ** 2)))
    log({"val_seqs": n, "pred_rms": sd, "pred_abs_q": np.quantile(np.abs(P), [0.5, 0.9, 0.99, 0.999]).tolist()})
    b_grid = np.asarray(pm.get("b_grid", np.round(np.arange(0.70, 1.3001, 0.025), 4)))
    s_mult = np.asarray(pm.get("s_mult", np.round(np.geomspace(0.5, 16, 21), 4)))
    s_grid = np.concatenate([s_mult * sd, [np.inf]])
    t0 = time.time()
    ST = np.zeros((len(b_grid), len(s_grid), n, 2, 6))
    STg = np.zeros_like(ST) if g is not None else None
    stats = SeqStats(Y)
    stats_g = SeqStats(Y, g) if g is not None else None
    del g
    for i, b in enumerate(b_grid):
        for j, s in enumerate(s_grid):
            Pm = apply_map(P, b, s)
            ST[i, j] = stats(Pm)
            if stats_g is not None:
                STg[i, j] = stats_g(Pm)
        log(f"grid row b={b} done {time.time() - t0:.0f}s")
    np.savez(run_dir / "logs" / "grid_stats.npz", ST=ST, STg=STg if STg is not None else np.zeros(0),
             b_grid=b_grid, s_grid=s_grid, grp=grp)
    res = summarise(ST, STg, b_grid, s_grid, grp, pm.get("n_folds", 2), sd)
    (run_dir / "postmap_fit.json").write_text(json.dumps(res, indent=1))
    log(res)
    return res


def summarise(ST, STg, b_grid, s_grid, grp, n_folds, sd):
    n = ST.shape[2]
    i1 = int(np.argmin(np.abs(b_grid - 1.0)))
    j1 = len(s_grid) - 1  # identity = (b=1, s=inf)
    assert abs(b_grid[i1] - 1.0) < 1e-9 and not np.isfinite(s_grid[j1])
    fold = np.arange(n) * n_folds // n  # contiguous halves in train index order (adjacent seqs stay together)

    def argmax(sel):
        sc = score(ST[:, :, sel])
        i, j = np.unravel_index(int(np.argmax(sc)), sc.shape)
        return int(i), int(j), float(sc[i, j] - sc[i1, j1])

    def pr(i, j):
        s = s_grid[j]
        return {"b": float(b_grid[i]), "s": float(s) if np.isfinite(s) else None,
                "s_over_rms": float(s / sd) if np.isfinite(s) else None}

    out = {"pred_rms": sd, "grid": {"b": b_grid.tolist(), "s_over_rms": (s_grid[:-1] / sd).tolist() + [None]}}
    i, j, g_in = argmax(np.ones(n, bool))
    out["full_fit"] = {**pr(i, j), "in_sample_gain": g_in}
    # cross-fitting: fold k evaluated with the params fitted on the other folds
    cf = np.zeros_like(ST[0, 0])
    cfg_ = np.zeros_like(STg[0, 0]) if STg is not None else None
    out["folds"] = []
    for k in range(n_folds):
        ik, jk, gk = argmax(fold != k)
        sel = fold == k
        cf[sel] = ST[ik, jk, sel]
        if STg is not None:
            cfg_[sel] = STg[ik, jk, sel]
        rec = {"fold": k, "n_fit": int((fold != k).sum()), **pr(ik, jk), "fit_gain": gk,
               "heldout_gain": float(score(ST[ik, jk, sel]) - score(ST[i1, j1, sel]))}
        if STg is not None:
            rec["heldout_gain_gA"] = float(score(STg[ik, jk, sel]) - score(STg[i1, j1, sel]))
        out["folds"].append(rec)
    base = ST[i1, j1]
    out["base_all"] = float(score(base))
    out["crossfit_all"] = float(score(cf))
    out["crossfit_gain_all"] = boot(cf, base)
    full = ST[i, j]
    out["fullfit_gain_all_insample"] = boot(full, base)
    if STg is not None:
        bg = STg[i1, j1]
        out["base_gA"] = float(score(bg))
        out["crossfit_gain_gA_check"] = boot(cfg_, bg)
        out["fullfit_gain_gA_insample_check"] = boot(STg[i, j], bg)
    out["by_unit"] = {}
    for u, lvl in enumerate(UNIT_LEVELS):
        sel = grp == u
        if not sel.any():
            continue
        r = {"n_seq": int(sel.sum()), "base": float(score(base[sel])),
             "crossfit_gain": float(score(cf[sel]) - score(base[sel])),
             "fullfit_gain": float(score(full[sel]) - score(base[sel]))}
        if STg is not None:
            r["crossfit_gain_gA"] = float(score(cfg_[sel]) - score(bg[sel]))
        out["by_unit"][str(lvl)] = r
    # profile of the full-fit surface (stability / flatness)
    sc = score(ST)
    out["profile_b_at_best_s"] = {str(b): float(sc[ii, j] - sc[i1, j1]) for ii, b in enumerate(b_grid)}
    out["profile_s_at_best_b"] = {("inf" if not np.isfinite(s) else f"{s / sd:.3f}"): float(sc[i, jj] - sc[i1, j1])
                                  for jj, s in enumerate(s_grid)}
    out["s_only_b1"] = {("inf" if not np.isfinite(s) else f"{s / sd:.3f}"): float(sc[i1, jj] - sc[i1, j1])
                        for jj, s in enumerate(s_grid)}
    if STg is not None:
        scg = score(STg)
        out["gA_surface_at_fullfit"] = float(scg[i, j] - scg[i1, j1])
        ig, jg = np.unravel_index(int(np.argmax(scg)), scg.shape)
        out["gA_argmax_check_only"] = {**pr(ig, jg), "gain": float(scg[ig, jg] - scg[i1, j1])}
    return out


def fitted_params(run_dir):
    r = json.loads((run_dir / "postmap_fit.json").read_text())["full_fit"]
    return r["b"], (r["s"] if r["s"] is not None else float("inf"))


def stage_apply(cfg, run_dir, log):
    b, s = fitted_params(run_dir)
    parent_dir = run_dir.parent / cfg["postmap"]["parent"]
    (run_dir / "preds").mkdir(exist_ok=True)
    for split in ("search", "vault"):
        src = np.load(parent_dir / "preds" / f"{split}.npy", mmap_mode="r")
        out = np.lib.format.open_memmap(run_dir / "preds" / f"{split}.npy", mode="w+", dtype=np.float32,
                                        shape=src.shape)
        for a in range(0, len(src), 64):
            out[a:a + 64] = apply_map(np.asarray(src[a:a + 64]), b, s)
        out[:, :WARMUP] = 0.0
        out.flush()
        log(f"applied b={b} s={s} to {split} {src.shape}")


def stage_export(cfg, run_dir, log):
    """Parent submission (model.onnx unchanged) + the map: solution.py reads input_constants["postmap"]."""
    b, s = fitted_params(run_dir)
    parent_sub = run_dir.parent / cfg["postmap"]["parent"] / "submission"
    sub = run_dir / "submission"
    sub.mkdir(exist_ok=True)
    shutil.copy(parent_sub / "model.onnx", sub / "model.onnx")
    k = json.loads((parent_sub / "input_constants.json").read_text())
    k["postmap"] = {"b": b, "s": s if np.isfinite(s) else None}
    (sub / "input_constants.json").write_text(json.dumps(k))
    shutil.copy(Path(__file__).with_name("solution_innov_fast.py"), sub / "solution.py")
    log(f"exported submission/ with postmap b={b} s={s}")


def main():
    from .main import config_hash, logger
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["valpred", "fit", "apply", "export", "all"])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg_path = Path(a.config)
    run_dir = cfg_path.parent
    cfg = json.loads(cfg_path.read_text())
    (run_dir / "logs").mkdir(exist_ok=True)
    log = logger(run_dir)
    log(f"postmap stage={a.stage} config_hash={config_hash(cfg)}")
    t0 = time.time()
    if a.stage in ("valpred", "all"):
        stage_valpred(cfg, run_dir, log)
    if a.stage in ("fit", "all"):
        stage_fit(cfg, run_dir, log)
    if a.stage in ("apply", "all"):
        stage_apply(cfg, run_dir, log)
    if a.stage in ("export", "all"):
        stage_export(cfg, run_dir, log)
    meta_p = run_dir / "train_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    meta.update(config_hash=config_hash(cfg), family="rnn_gru", parent=cfg["postmap"]["parent"])
    meta.setdefault("stage_s", {})[a.stage] = time.time() - t0
    meta_p.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
