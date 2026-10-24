"""Export a trained sequence model as a submission directory: solution.py + model.onnx."""
import shutil
from pathlib import Path

import torch

from . import models


def export_submission(model, cfg, sub_dir):
    sub_dir = Path(sub_dir)
    sub_dir.mkdir(parents=True, exist_ok=True)
    mod = models.get(cfg["model"])
    step = mod.StepWrapper(model.cpu().eval())
    names = step.state_names()
    torch.onnx.export(step, step.example_inputs(), str(sub_dir / "model.onnx"),
                      input_names=["features", *names], output_names=["prediction", *[f"next_{n}" for n in names]],
                      opset_version=17, dynamo=False)
    shutil.copy(Path(__file__).with_name("solution_template.py"), sub_dir / "solution.py")
    return sub_dir
