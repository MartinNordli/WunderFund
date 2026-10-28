"""Model registry. Each module exposes build(cfg) -> nn.Module with .family, forward(x, state)
returning (pred, state), init_state(batch, device), and a StepWrapper for ONNX export."""
from . import gru, gru_hft2, gru_innov

REGISTRY = {"gru": gru, "gru_innov": gru_innov, "gru_hft2": gru_hft2}


def get(name):
    return REGISTRY[name]
