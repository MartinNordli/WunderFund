"""Model registry. Each module exposes build(cfg) -> nn.Module with .family, forward(x, state)
returning (pred, state), init_state(batch, device), and a StepWrapper for ONNX export."""
from . import gru, gru_lattice

REGISTRY = {"gru": gru, "gru_lattice": gru_lattice}


def get(name):
    return REGISTRY[name]
