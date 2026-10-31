"""e-5: deterministic test-time feature-block-mask ensemble for a gru_innov model (no training).

Each member is ONE fixed keep-mask over the 227-column GRU input (x 112 | e 112 | 3 event bits; the
event bits are never masked, as in training), applied after the innovations are computed from the
clean x, with no rescaling (as cons-speckle-1 was trained). The ensemble prediction is the mean of the
K masked passes of the same weights. Masks are constants, so everything is deterministic.

Member spec strings (column indices into the 224 x|e columns):
  none                 unmasked
  i1vol                i1_v0..i1_v21 x+e (the block trained with i1vol_drop_p)
  blk:a-b              feature block a..b-1, x and e together
  col<p>_s<k>          independent per-column drop with prob p (the col_drop_p distribution), rng seed k
  part<n>_<j>_s<k>     columns permuted by seed k, split in n chunks, chunk j dropped (j = 0..3 are disjoint)
  fpart<n>_<j>_s<k>    same over the 112 features, x and e of a feature dropped together
  a+b                  union of the drops of a and b

  python -m src.tta_mask stage0 --config runs/<id>/config.json --parent runs/<parent>   (val gate)
  python -m src.tta_mask predict --config ... --parent ... --members m1,m2,m3,m4         (search/vault)
  python -m src.tta_mask export --config ... --parent ... --members ...                  (submission)
"""
import argparse
import itertools
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .data import WARMUP, load_split
from .models.gru_innov import I1_VOL, NF

N_IN = 2 * NF + 3


def member_mask(spec):
    """spec -> float32 (227,) keep-mask."""
    keep = np.ones(N_IN, np.float32)
    for part in spec.split("+"):
        drop = np.zeros(2 * NF, bool)
        if part == "none":
            pass
        elif part == "i1vol":
            drop[I1_VOL[0]:I1_VOL[1]] = drop[NF + I1_VOL[0]:NF + I1_VOL[1]] = True
        elif part.startswith("blk:"):
            a, b = map(int, part[4:].split("-"))
            drop[a:b] = drop[NF + a:NF + b] = True
        elif part.startswith("col"):
            p, s = part[3:].split("_s")
            drop = np.random.default_rng(1000 + int(s)).random(2 * NF) < float(p)
        elif part.startswith("part") or part.startswith("fpart"):
            feat = part.startswith("f")
            n, j, s = part[5 if feat else 4:].split("_")
            m = NF if feat else 2 * NF
            chunk = np.array_split(np.random.default_rng(2000 + int(s[1:])).permutation(m), int(n))[int(j)]
            drop[chunk] = True
            if feat:
                drop[NF + chunk] = True
        else:
            raise ValueError(part)
        keep[:2 * NF][drop] = 0.0
    return keep


def load_parent(parent, device="cpu"):
    from . import models
    cfg = json.loads((Path(parent) / "config.json").read_text())
    model = models.get(cfg["model"]).build(cfg)
    model.load_state_dict(torch.load(Path(parent) / "ckpt" / "model.pt", map_location="cpu"))
    return model.to(device).eval(), cfg


@torch.no_grad()
def predict_members(model, X, idx, masks, out=None, batch_size=128, chunk=2500, log=print):
    """Per-member predictions, float32 (M, n, T, 2) in sorted(idx) order, warm-up rows 0.
    The front-end runs once per chunk; each member carries its own GRU state."""
    idx = np.sort(np.asarray(idx))
    M, T = len(masks), X.shape[1]
    if out is None:
        out = np.zeros((M, len(idx), T, 2), np.float32)
    mk = torch.from_numpy(np.stack(masks))
    L = model.layers
    t0 = time.time()
    for b0 in range(0, len(idx), batch_size):
        b = idx[b0:b0 + batch_size]
        st = model.init_state(len(b), "cpu")
        prev, seen = st[L], st[L + 1]
        hs = [list(st[:L]) for _ in range(M)]
        for c0 in range(0, T, chunk):
            x = torch.from_numpy(np.ascontiguousarray(X[b, c0:c0 + chunk], dtype=np.float32))
            inp, _, _ = model.features(x, prev, seen)
            prev, seen = x[:, -1:], torch.ones_like(seen)
            for m in range(M):
                p, hs[m] = model.gru(inp * mk[m], hs[m])
                out[m, b0:b0 + len(b), c0:c0 + chunk] = p.numpy()
        log(f"  batch {b0 // batch_size + 1}/{(len(idx) + batch_size - 1) // batch_size} {time.time() - t0:.0f}s")
    out[:, :, :WARMUP] = 0.0
    return out


def wp_all_rows(y, p):
    """eval/metric.py global WP over rows >= WARMUP with a finite target (all-rows view)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
    import metric
    yy = np.asarray(y[:, WARMUP:]).reshape(-1, 2)
    pp = np.asarray(p[:, WARMUP:]).reshape(-1, 2)
    fin = np.isfinite(yy).all(1)
    return metric.global_wp(np.where(np.isfinite(yy), yy, 0), pp, fin)["score"]


MEMBERS = (["none", "i1vol"] + [f"col0.05_s{k}" for k in range(4)] + [f"col0.15_s{k}" for k in range(2)]
           + [f"part20_{j}_s0" for j in range(4)] + [f"part10_{j}_s0" for j in range(4)]
           + [f"part5_{j}_s0" for j in range(4)] + [f"fpart20_{j}_s0" for j in range(4)]
           + ["blk:22-44", "blk:104-112", "blk:96-104", "blk:44-52"])

SETS = {
    "none+i1vol+col5x2": ["none", "i1vol", "col0.05_s0", "col0.05_s1"],
    "col5x4": [f"col0.05_s{k}" for k in range(4)],
    "none+col5x3": ["none"] + [f"col0.05_s{k}" for k in range(3)],
    "col15x2+none+i1vol": ["none", "i1vol", "col0.15_s0", "col0.15_s1"],
    "part20x4": [f"part20_{j}_s0" for j in range(4)],
    "none+part20x3": ["none"] + [f"part20_{j}_s0" for j in range(3)],
    "none+i1vol+part20x2": ["none", "i1vol", "part20_0_s0", "part20_1_s0"],
    "part10x4": [f"part10_{j}_s0" for j in range(4)],
    "none+part10x3": ["none"] + [f"part10_{j}_s0" for j in range(3)],
    "part5x4": [f"part5_{j}_s0" for j in range(4)],
    "none+part5x3": ["none"] + [f"part5_{j}_s0" for j in range(3)],
    "fpart20x4": [f"fpart20_{j}_s0" for j in range(4)],
    "none+fpart20x3": ["none"] + [f"fpart20_{j}_s0" for j in range(3)],
    "none+i1vol+i0vol+afeat": ["none", "i1vol", "blk:22-44", "blk:104-112"],
    "none+i1vol+i1trade+i0trade": ["none", "i1vol", "blk:96-104", "blk:44-52"],
}


def stage0(cfg, run_dir, parent, log):
    model, pcfg = load_parent(parent)
    tr = load_split("train")
    idx = np.arange(len(tr["folds"]))
    val = idx[tr["folds"] == 0][: pcfg.get("val_seqs", 256)]
    d = run_dir / "stage0"
    d.mkdir(exist_ok=True)
    path = d / "member_val_preds.npy"
    names_path = d / "members.json"
    if path.exists() and names_path.exists() and json.loads(names_path.read_text()) == MEMBERS:
        P = np.load(path, mmap_mode="r")
        log(f"reusing {path}")
    else:
        P = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(MEMBERS), len(val), 20000, 2))
        t0 = time.time()
        predict_members(model, tr["X"], val, [member_mask(m) for m in MEMBERS], out=P, log=log)
        P.flush()
        names_path.write_text(json.dumps(MEMBERS))
        log(f"member preds {P.shape} in {time.time() - t0:.0f}s")
    y = np.asarray(tr["y"][np.sort(val)])
    halves = {"all": np.arange(len(val)), "A": np.arange(len(val) // 2), "B": np.arange(len(val) // 2, len(val))}
    col = {m: i for i, m in enumerate(MEMBERS)}

    def score(p, h):
        return wp_all_rows(y[halves[h]], p[halves[h]])

    base = {h: score(P[0], h) for h in halves}
    res = {"base_none": base, "members": {}, "sets": {}}
    log(f"unmasked val wp all {base['all']:.5f} A {base['A']:.5f} B {base['B']:.5f}")
    rms_ref = float(np.sqrt(np.mean(np.asarray(P[0][:, WARMUP:]) ** 2)))
    for m in MEMBERS:
        p = P[col[m]]
        r = {h: score(p, h) - base[h] for h in halves}
        r["rms_vs_none"] = float(np.sqrt(np.mean((np.asarray(p[:, WARMUP:]) - np.asarray(P[0][:, WARMUP:])) ** 2)))
        res["members"][m] = r
        log(f"member {m:>14s} gain all {r['all']:+.5f} A {r['A']:+.5f} B {r['B']:+.5f} rms_vs_none {r['rms_vs_none']:.4f}")
    for name, ms in SETS.items():
        p = np.mean([P[col[m]] for m in ms], 0)
        r = {h: score(p, h) - base[h] for h in halves}
        pair = [float(np.sqrt(np.mean((np.asarray(P[col[a]][:, WARMUP:]) - np.asarray(P[col[b]][:, WARMUP:])) ** 2)))
                for a, b in itertools.combinations(ms, 2)]
        r["pair_rms_mean"], r["pair_rms_max"] = float(np.mean(pair)), float(np.max(pair))
        r["members"] = ms
        res["sets"][name] = r
        log(f"set {name:>28s} gain all {r['all']:+.5f} A {r['A']:+.5f} B {r['B']:+.5f} pair_rms {r['pair_rms_mean']:.4f}")
    # cross-fit: choose on one half, report on the other
    cf = {}
    for sel, ev in (("A", "B"), ("B", "A")):
        best = max(SETS, key=lambda n: res["sets"][n][sel])
        cf[f"select_{sel}"] = {"chosen": best, "gain_on_select": res["sets"][best][sel],
                               f"gain_on_{ev}": res["sets"][best][ev]}
        log(f"cross-fit select on {sel}: {best} ({res['sets'][best][sel]:+.5f}) -> {ev} {res['sets'][best][ev]:+.5f}")
    res["crossfit"] = cf
    res["pred_rms_none"] = rms_ref
    (d / "stage0.json").write_text(json.dumps(res, indent=1))
    return res


def stage_predict(run_dir, parent, members, log):
    model, _ = load_parent(parent)
    masks = [member_mask(m) for m in members]
    (run_dir / "preds").mkdir(exist_ok=True)
    for split in ("search", "vault"):
        X = load_split(split)["X"]
        t0 = time.time()
        acc = np.zeros((len(X), X.shape[1], 2), np.float32)
        for b0 in range(0, len(X), 128):
            b = np.arange(b0, min(b0 + 128, len(X)))
            p = predict_members(model, X, b, masks, log=lambda s: None)
            acc[b] = p.mean(0)
            log(f"  {split} {b[-1] + 1}/{len(X)} {time.time() - t0:.0f}s")
        acc[:, :WARMUP] = 0.0
        np.save(run_dir / "preds" / f"{split}.npy", acc)
        log(f"predicted {split} {acc.shape} in {time.time() - t0:.0f}s")


def stage_export(cfg, run_dir, parent, members, log):
    """Parent's submission (lean core, constants) -> batch-K core with a ReduceMean before the head;
    the K constant masks go to input_constants.json and are applied by the numpy front-end."""
    import onnx
    from .fast_innov import build_graph
    from onnx import numpy_helper
    src, sub = Path(parent) / "submission", run_dir / "submission"
    sub.mkdir(parents=True, exist_ok=True)
    k = json.loads((src / "input_constants.json").read_text())
    m = onnx.load(str(src / "model.onnx"))  # already lean: event-bit columns remapped to cells
    init = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    grus = [n for n in m.graph.node if n.op_type == "GRU"]
    layers = [(init[g.input[1]], init[g.input[2]], init[g.input[3]], list(g.attribute)) for g in grus]
    core = (layers, init["Wh"], init["bh"], m.ir_version)
    K = len(members)
    n_in = layers[0][0].shape[-1]  # 224 + event cells (the lean core's input layout)
    onnx.save(build_graph([core], n_in, m.ir_version, batch=K), str(sub / "model.onnx"))
    masks = np.ones((K, n_in), np.float32)
    masks[:, :2 * NF] = np.stack([member_mask(s)[:2 * NF] for s in members])
    k.update(test_masks=masks.tolist(), test_mask_members=list(members))
    (sub / "input_constants.json").write_text(json.dumps(k))
    shutil.copy(Path(__file__).with_name("solution_innov_fast_k.py"), sub / "solution.py")
    log(f"exported batch-{K} submission to {sub}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["stage0", "predict", "export"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--members", default="")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    run_dir = Path(a.config).parent
    cfg = json.loads(Path(a.config).read_text())
    (run_dir / "logs").mkdir(exist_ok=True)
    f = open(run_dir / "logs" / "tta.log", "a")

    def log(s):
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()
    members = [m for m in a.members.split(",") if m]
    if a.stage == "stage0":
        stage0(cfg, run_dir, a.parent, log)
    elif a.stage == "predict":
        stage_predict(run_dir, a.parent, members, log)
    else:
        stage_export(cfg, run_dir, a.parent, members, log)


if __name__ == "__main__":
    main()
