"""Model registry. Each module exposes build(cfg) -> nn.Module with .family, forward(x, state)
returning (pred, state), init_state(batch, device), and a StepWrapper for ONNX export."""
from . import gru, gru_innov, gru_innov_mimo

REGISTRY = {"gru": gru, "gru_innov": gru_innov, "gru_innov_mimo": gru_innov_mimo}


def get(name):
    return REGISTRY[name]
