"""Random-weight e-1 export (K=4, 2x128) for timing only: runs/ts-e1-1/timing/sub_random/."""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, torch
from src.data import load_split
from src.models import gru_innov_be
from src.export import export_submission
torch.manual_seed(0)
m = gru_innov_be.build({"hidden": 128, "layers": 2, "be_k": int(sys.argv[1]) if len(sys.argv) > 1 else 4}).eval()
m.fit_constants(load_split("train")["X"], np.arange(64), seed=0)
export_submission(m, {"model": "gru_innov_be"}, "/cluster/home/martnal/WunderFund/runs/ts-e1-1/timing/sub_random")
print("ok")
