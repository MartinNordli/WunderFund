"""d-8: epoch-reset causal output smoothing (post-process on a trained model's predictions, no retraining).

Per target k and row s (causal, sequence-wise):
  ev_s  = any change of the i0 price columns 0:22 vs row s-1 (the front-end's first event bit; 0 at s=0)
  age_s = 0 if s == 0 or ev_s else age_{s-1} + 1          (steps since the last i0 price change)
  q_s   = p_s on the first predicted row (s == 99) and on every row with age_s == 0, else
  q_s   = beta[b(age_s), k] * q_{s-1} + (1 - beta[b(age_s), k]) * p_s,  b = 0 (1-9), 1 (10-99), 2 (>=100)
The EMA starts at the first predicted row (stored predictions have warm-up rows 0). float32 arithmetic in
the same order as src/solution_innov_fast_smooth.py, so the offline and row-by-row paths agree bit-for-bit
given the same p.

CLI (run through bin/launch, cwd = worktree):
  python -m src.smooth valpred --run-dir runs/pp-d8-1 --parent runs/cons-level-1   # CPU predict 256 val seqs
  python -m src.smooth fit     --run-dir runs/pp-d8-1                              # 2-fold cross-fit + full fit
  python -m src.smooth apply   --run-dir runs/pp-d8-1 --parent runs/cons-level-1   # search/vault preds + submission
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

WARMUP, CLIP = 99, 2.0
PRICE = (0, 22)              # i0 price columns: EVENT_GROUPS[0]
EDGES = (10, 100)            # bucket b = searchsorted(EDGES, age, 'right'): 1-9 -> 0, 10-99 -> 1, >=100 -> 2
NB = 3


def event_age(Xp):
    """Xp: (n, T, 22) i0 price columns. Returns ev (n, T) bool and age (n, T) int32."""
    n, T, _ = Xp.shape
    ev = np.zeros((n, T), dtype=bool)
    ev[:, 1:] = (Xp[:, 1:] != Xp[:, :-1]).any(-1)
    reset = ev.copy()
    reset[:, 0] = True
    # age = s - (index of the last reset at or before s)
    idx = np.where(reset, np.arange(T)[None], 0)
    last = np.maximum.accumulate(idx, axis=1)
    age = (np.arange(T)[None] - last).astype(np.int32)
    return ev, age


def bucket(age):
    return np.searchsorted(np.asarray(EDGES), age, side="right").astype(np.int8)


def smooth(p, age, beta):
    """p (n, T, 2) float32 (warm-up rows ignored), age (n, T), beta (3, 2). Returns float32 (n, T, 2), warm-up 0."""
    beta = np.asarray(beta, dtype=np.float32).reshape(NB, 2)
    omb = (np.float32(1) - beta).astype(np.float32)
    n, T, _ = p.shape
    out = np.zeros_like(p, dtype=np.float32)
    b = bucket(age)
    q = p[:, WARMUP].astype(np.float32).copy()
    out[:, WARMUP] = q
    for s in range(WARMUP + 1, T):
        ps = p[:, s]
        bs = b[:, s]
        q = q * beta[bs] + ps * omb[bs]
        r = age[:, s] == 0
        if r.any():
            q[r] = ps[r]
        out[:, s] = q
    return out


class WP:
    """All-rows |y|-weighted Pearson (eval/metric.py formula) on rows >= 99 with finite y."""

    def __init__(self, y):
        y = np.asarray(y[:, WARMUP:], dtype=np.float32)
        self.fin = np.isfinite(y)
        yc = np.clip(np.where(self.fin, y, 0), -CLIP, CLIP).astype(np.float64)
        self.y, self.w = yc, np.abs(yc) * self.fin

    def per_target(self, p, rows=None):
        p = np.clip(p[:, WARMUP:].astype(np.float64), -CLIP, CLIP)
        r = []
        for k in range(2):
            w = self.w[..., k] if rows is None else self.w[..., k] * rows
            y, pk = self.y[..., k], p[..., k]
            W = w.sum()
            yc, pc = y - (w * y).sum() / W, pk - (w * pk).sum() / W
            r.append(float((w * yc * pc).sum() / np.sqrt((w * yc * yc).sum() * (w * pc * pc).sum())))
        return np.array(r)

    def __call__(self, p, rows=None):
        return float(self.per_target(p, rows).mean())


FINE = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]


def fit_beta(p, age, wp, shared=True, passes=3, log=print):
    """Coordinate descent on the grid, per bucket (and per target unless shared). Targets decouple in the
    metric (mean of two per-target correlations), so per-target fitting optimises each column alone."""
    beta = np.zeros((NB, 2), dtype=np.float32)
    cur = wp.per_target(smooth(p, age, beta))
    for it in range(passes):
        changed = False
        for b in range(NB):
            cols = [(0, 1)] if shared else [(0,), (1,)]
            for c in cols:
                best_v, best_s = beta[b, c[0]], (cur[list(c)]).mean()
                for v in GRID:
                    if v == beta[b, c[0]]:
                        continue
                    t = beta.copy()
                    t[b, list(c)] = v
                    sc = wp.per_target(smooth(p, age, t))
                    if sc[list(c)].mean() > best_s + 1e-7:
                        best_v, best_s, best_sc = v, sc[list(c)].mean(), sc
                if best_v != beta[b, c[0]]:
                    beta[b, list(c)] = best_v
                    cur = best_sc
                    changed = True
        log({"pass": it, "shared": shared, "beta": beta.tolist(), "wp": cur.tolist(), "mean": float(cur.mean())})
        if not changed:
            break
    return beta, cur


def val_index(D):
    folds = np.load(D / "train_folds.npy")
    return np.where(folds == 0)[0][:256]  # = src.main.split_indices internal val (val_seqs 256)


def cmd_valpred(a, D):
    import torch
    from src.main import load_model
    torch.set_num_threads(a.threads)
    from src.train import predict
    cfg = json.loads((a.parent / "config.json").read_text())
    model = load_model(cfg, a.parent, "cpu")
    X = np.load(D / "train_X.npy", mmap_mode="r")
    val = val_index(D)
    t0 = time.time()
    # parity spot check vs the parent's stored GPU preds: first vault sequence
    Xv = np.load(D / "vault_X.npy", mmap_mode="r")
    pc = predict(model, Xv, np.array([0]), batch_size=1, device="cpu")[0]
    pv = np.asarray(np.load(a.parent / "preds" / "vault.npy", mmap_mode="r")[0])
    print("parity vault[0] cpu vs stored max abs", float(np.abs(pc - pv).max()), flush=True)
    p = predict(model, X, val, batch_size=64, device="cpu")
    out = a.run_dir / "cache"
    out.mkdir(exist_ok=True)
    np.save(out / "val_preds.npy", p)
    print("val preds", p.shape, f"{time.time() - t0:.0f}s", flush=True)


def load_val(a, D):
    val = val_index(D)
    p = np.load(a.run_dir / "cache" / "val_preds.npy")
    X = np.load(D / "train_X.npy", mmap_mode="r")
    Xp = np.stack([np.asarray(X[i, :, PRICE[0]:PRICE[1]]) for i in val])
    y = np.load(D / "train_y.npy", mmap_mode="r")
    y = np.stack([np.asarray(y[i]) for i in val])
    _, age = event_age(Xp)
    return p, age, y


def bucket_effect(p, q, age, y):
    """WP of base vs smoothed restricted to rows of each bucket (age 0 = event rows, unchanged)."""
    wp = WP(y)
    b = bucket(age[:, WARMUP:])
    out = {}
    for name, rows in (("age0", age[:, WARMUP:] == 0), ("1-9", (b == 0) & (age[:, WARMUP:] > 0)),
                       ("10-99", b == 1), (">=100", b == 2)):
        out[name] = {"share_w": float((wp.w * rows[..., None]).sum() / wp.w.sum()),
                     "base": wp(p, rows), "smooth": wp(q, rows)}
        out[name]["delta"] = out[name]["smooth"] - out[name]["base"]
    return out


def cmd_fit(a, D):
    p, age, y = load_val(a, D)
    if a.nseq:  # smoke test
        p, age, y = p[:a.nseq], age[:a.nseq], y[:a.nseq]
    log_f = open(a.run_dir / "logs" / (f"fit_smooth_smoke{a.nseq}.log" if a.nseq else "fit_smooth.log"), "a")

    def log(x):
        s = json.dumps(x)
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(p))
    halves = [np.sort(perm[: len(p) // 2]), np.sort(perm[len(p) // 2:])]
    res = {"n_val": len(p), "folds": []}
    part = a.run_dir / "cache" / f"crossfit_{len(p)}.json"
    if part.exists():
        res = json.loads(part.read_text())
    for shared in (() if part.exists() else (True, False)):
        cross = np.zeros_like(p)
        for f in range(2):
            tr, te = halves[f], halves[1 - f]
            beta, sc_tr = fit_beta(p[tr], age[tr], WP(y[tr]), shared=shared, log=log)
            q_te = smooth(p[te], age[te], beta)
            cross[te] = q_te
            base_te, sm_te = WP(y[te]).per_target(p[te]), WP(y[te]).per_target(q_te)
            r = {"shared": shared, "fit_on": f, "beta": beta.tolist(), "train_wp": sc_tr.tolist(),
                 "heldout_base": base_te.tolist(), "heldout_smooth": sm_te.tolist(),
                 "heldout_gain": float(sm_te.mean() - base_te.mean())}
            res["folds"].append(r)
            log(r)
        wp = WP(y)
        base, cf = wp.per_target(p), wp.per_target(cross)
        res[f"crossfit_{'shared' if shared else 'pertarget'}"] = {
            "base": base.tolist(), "smooth": cf.tolist(), "gain": float(cf.mean() - base.mean()),
            "gain_t": (cf - base).tolist()}
        log({"crossfit": shared, **res[f"crossfit_{'shared' if shared else 'pertarget'}"]})
    part.write_text(json.dumps(res))
    # full fit on all 256 (both variants), per-bucket effects in-sample
    for shared in (True, False):
        beta, sc = fit_beta(p, age, WP(y), shared=shared, log=log)
        q = smooth(p, age, beta)
        key = "shared" if shared else "pertarget"
        res[f"full_{key}"] = {"beta": beta.tolist(), "wp": sc.tolist(), "base": WP(y).per_target(p).tolist(),
                              "buckets": bucket_effect(p, q, age, y)}
        log({f"full_{key}": res[f"full_{key}"]})
    # 1-D profile: one bucket smoothed at a time (shared over targets), plus all buckets at one beta.
    # Gains on all 256, on each half, per target, and restricted to the rows of that bucket.
    wp_all, wp_h = WP(y), [WP(y[h]) for h in halves]
    base_all, base_h = wp_all.per_target(p), [w.per_target(p[h]) for w, h in zip(wp_h, halves)]
    bk = bucket(age[:, WARMUP:])
    brow = [(bk == 0) & (age[:, WARMUP:] > 0), bk == 1, bk == 2]
    prof = []
    for b in list(range(NB)) + ["all"]:
        for v in FINE:
            t = np.zeros((NB, 2), dtype=np.float32)
            if b == "all":
                t[:] = v
            else:
                t[b] = v
            q = smooth(p, age, t)
            g = wp_all.per_target(q) - base_all
            r = {"bucket": b, "beta": v, "gain": float(g.mean()), "gain_t": g.tolist(),
                 "gain_half": [float((w.per_target(q[h]) - bh).mean()) for w, h, bh in zip(wp_h, halves, base_h)]}
            if b != "all":
                r["in_bucket_gain"] = wp_all(q, brow[b]) - wp_all(p, brow[b])
            prof.append(r)
            log(r)
    res["profile"] = prof
    if a.nseq:
        return
    (a.run_dir / "smooth_fit.json").write_text(json.dumps(res, indent=1))


def cmd_apply(a, D):
    fitres = json.loads((a.run_dir / "smooth_fit.json").read_text())
    variant = a.variant
    beta = np.array(fitres[f"full_{variant}"]["beta"], dtype=np.float32)
    print("applying", variant, beta.tolist(), flush=True)
    (a.run_dir / "preds").mkdir(exist_ok=True)
    for split in ("search", "vault"):
        t0 = time.time()
        X = np.load(D / f"{split}_X.npy", mmap_mode="r")
        P = np.load(a.parent / "preds" / f"{split}.npy", mmap_mode="r")
        assert P.shape == (X.shape[0], X.shape[1], 2), (P.shape, X.shape)
        out = np.lib.format.open_memmap(a.run_dir / "preds" / f"{split}.npy", mode="w+", dtype=np.float32,
                                        shape=P.shape)
        for i in range(0, len(P), a.chunk):
            sl = slice(i, min(i + a.chunk, len(P)))
            _, age = event_age(np.asarray(X[sl, :, PRICE[0]:PRICE[1]]))
            out[sl] = smooth(np.asarray(P[sl]), age, beta)
        out.flush()
        print(split, P.shape, f"{time.time() - t0:.0f}s", flush=True)
    sub = a.run_dir / "submission"
    sub.mkdir(exist_ok=True)
    for f in ("model.onnx", "input_constants.json"):
        shutil.copy(a.parent / "submission" / f, sub / f)
    shutil.copy(Path(__file__).with_name("solution_innov_fast_smooth.py"), sub / "solution.py")
    (sub / "smooth.json").write_text(json.dumps({"beta": beta.tolist(), "edges": list(EDGES),
                                                 "price_cols": list(PRICE), "variant": variant}))
    print("submission written", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["valpred", "fit", "apply"])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--parent", type=Path, default=None)
    ap.add_argument("--variant", default="shared", choices=["shared", "pertarget"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--nseq", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=64)
    a = ap.parse_args()
    from src.data import data_dir
    D = data_dir()
    (a.run_dir / "logs").mkdir(exist_ok=True)
    {"valpred": cmd_valpred, "fit": cmd_fit, "apply": cmd_apply}[a.cmd](a, D)


if __name__ == "__main__":
    main()
