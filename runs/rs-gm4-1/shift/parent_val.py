"""Internal val (256 fold-0 train seqs, train labels) of the parent cons-ep6-1 checkpoint, unweighted and
gm-4 sequence-weighted, for a like-for-like comparison with rs-gm4-1's val_wp / val_wp_w."""
import json
import numpy as np
from src.data import load_split
from src.main import load_model, split_indices
from src.train import score_internal
from pathlib import Path

R = Path("/cluster/home/martnal/WunderFund/runs")
cfg = json.loads((R / "cons-ep6-1/config.json").read_text())
tr = load_split("train")
_, val = split_indices(cfg, tr["folds"])
w = np.load(R / "rs-gm4-1/shift/weights_tau0.5.npy")
out = {}
for rid in ("cons-ep6-1", "rs-gm4-1"):
    m = load_model(cfg, R / rid)
    u, wv = score_internal(m, tr["X"], tr["y"], val, "cuda", w)
    out[rid] = {"val_wp": u, "val_wp_w": wv}
print(json.dumps(out, indent=1))
(R / "rs-gm4-1/shift/parent_val.json").write_text(json.dumps(out, indent=1))
