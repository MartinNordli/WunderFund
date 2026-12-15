"""Export a random-weight sentinel gru_innov (train constants) for timing the front-end only."""
import sys
import numpy as np
sys.path.insert(0, ".")
from src.data import load_split
from src.models import gru_innov
from src.export import export_submission
m = gru_innov.build({"hidden": 128, "layers": 2, "sentinel": True}).eval()
m.fit_constants(load_split("train")["X"], np.arange(200), seed=0)
export_submission(m, {"model": "gru_innov"}, "/cluster/home/martnal/WunderFund/runs/cons-d6-1/stage0/timing_sub")
print("ok")
