"""Reviewer check: the cons-d7-1 ONNX graph equals cons-level-1's in structure (ops, node order, I/O, initializer
names/shapes); only weight values may differ. Writes runs/cons-d7-1/review/graph_check.json."""
import json
from pathlib import Path

import onnx

R = Path("/cluster/home/martnal/WunderFund/runs")


def sig(p):
    m = onnx.load(str(p))
    g = m.graph
    return {"ops": [(n.op_type, list(n.input), list(n.output)) for n in g.node],
            "inputs": [(i.name, str(i.type)) for i in g.input], "outputs": [(o.name, str(o.type)) for o in g.output],
            "inits": sorted((t.name, list(t.dims), t.data_type) for t in g.initializer),
            "opset": [(o.domain, o.version) for o in m.opset_import]}


a, b = sig(R / "cons-d7-1/submission/model.onnx"), sig(R / "cons-level-1/submission/model.onnx")
out = {k: a[k] == b[k] for k in a}
out["n_nodes"] = [len(a["ops"]), len(b["ops"])]
out["n_inits"] = [len(a["inits"]), len(b["inits"])]
(R / "cons-d7-1/review/graph_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
