"""Export a randomly initialised gru_event model (timing probe only) to runs/agg-sig2-1/probe_sub."""
import torch
from src.export import export_submission
from src.models import gru_event

torch.manual_seed(0)
m = gru_event.build({"hidden": 128, "layers": 2, "slow_hidden": 64}).eval()
print(export_submission(m, {"model": "gru_event"}, "/cluster/home/martnal/WunderFund/runs/agg-sig2-1/probe_sub"))
