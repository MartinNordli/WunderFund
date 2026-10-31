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
    if hasattr(step, "write_onnx"):  # hand-built graph (e.g. gru_innov_be)
        step.write_onnx(str(sub_dir / "model.onnx"))
    else:
        torch.onnx.export(step, step.example_inputs(), str(sub_dir / "model.onnx"),
                          input_names=["features", *names], output_names=["prediction", *[f"next_{n}" for n in names]],
                          opset_version=17, dynamo=False)
    template, extra = step.solution_files() if hasattr(step, "solution_files") else ("solution_template.py", {})
    for name, text in extra.items():
        (sub_dir / name).write_text(text)
    shutil.copy(Path(__file__).with_name(template), sub_dir / "solution.py")
    if hasattr(step, "postprocess"):
        step.postprocess(sub_dir)
    return sub_dir
