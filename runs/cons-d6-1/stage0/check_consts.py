"""fit_ar1 refactor check: sentinel=False reproduces cons-level-1's constants; print sentinel=True ones."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from src.data import load_split
from src.main import split_indices
from src.features import fit_ar1
tr = load_split("train")
cfg = json.load(open("/cluster/home/martnal/WunderFund/runs/cons-d6-1/config.json"))
idx, _ = split_indices(cfg, tr["folds"])
k = json.load(open("/cluster/home/martnal/WunderFund/runs/cons-level-1/submission/input_constants.json"))
a = fit_ar1(tr["X"], idx, seed=0)
print("max |phi diff|", np.abs(a["phi"] - k["phi"]).max(), "c", np.abs(a["c"] - k["c"]).max(),
      "inv_sigma", np.abs(1 / a["sigma"] - np.asarray(k["inv_sigma"])).max())
b = fit_ar1(tr["X"], idx, seed=0, sentinel=True)
print("non-sentinel cols identical:", bool((b["phi"][:109] == a["phi"][:109]).all() and (b["sigma"][:109] == a["sigma"][:109]).all()))
print("sentinel phi", b["phi"][109:], "c", b["c"][109:], "sigma", b["sigma"][109:])
