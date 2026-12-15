"""Rewrite a gru_innov core (features[1,1,227] -> 2 GRU -> head) into a 4-node graph:
GRU0 -> GRU1 (fed by Y_h of GRU0) -> MatMul -> Add, no Transpose/Squeeze.
Event-bit columns are reordered to the 4 contiguous groups [0:22, 22:44, 44:52, 52:74]
(a zero column for 22:44), so the front-end can use one logical_or.reduceat.
Usage: python lean_graph.py in.onnx out.onnx"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

src, dst = sys.argv[1:3]
m = onnx.load(src)
g = m.graph
init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
consts = {}
for n in g.node:
    if n.op_type == "Constant":
        consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
grus = [n for n in g.node if n.op_type == "GRU"]
mm = [n for n in g.node if n.op_type == "MatMul"][0]
add = [n for n in g.node if n.op_type == "Add"][0]
assert len(grus) == 2
W0 = init[grus[0].input[1]]                       # [1, 384, 227]
assert W0.shape[-1] == 227, W0.shape
NF = 112
old_bits = W0[..., 2 * NF:]                        # columns for groups (0,22), (52,74), (44,52)
new_bits = np.stack([old_bits[..., 0], np.zeros_like(old_bits[..., 0]), old_bits[..., 2], old_bits[..., 1]], -1)
W0n = np.concatenate([W0[..., :2 * NF], new_bits], -1).astype(np.float32)
bias_name = [i for i in add.input if i in init][0]
inits = [numpy_helper.from_array(W0n, "W0"),
         numpy_helper.from_array(init[grus[0].input[2]], "R0"),
         numpy_helper.from_array(init[grus[0].input[3]], "B0"),
         numpy_helper.from_array(init[grus[1].input[1]], "W1"),
         numpy_helper.from_array(init[grus[1].input[2]], "R1"),
         numpy_helper.from_array(init[grus[1].input[3]], "B1"),
         numpy_helper.from_array(init[mm.input[1]], "Wh"),
         numpy_helper.from_array(init[bias_name], "bh")]
nodes = [
    helper.make_node("GRU", ["features", "W0", "R0", "B0", "", "hidden_0"], ["", "next_hidden_0"], name="gru0"),
    helper.make_node("GRU", ["next_hidden_0", "W1", "R1", "B1", "", "hidden_1"], ["", "next_hidden_1"], name="gru1"),
    helper.make_node("MatMul", ["next_hidden_1", "Wh"], ["mm"], name="head_mm"),
    helper.make_node("Add", ["mm", "bh"], ["prediction"], name="head_add"),
]
for new, old in zip(nodes[:2], grus):
    new.attribute.extend(old.attribute)
f32 = TensorProto.FLOAT
graph = helper.make_graph(
    nodes, "gru_innov_lean",
    [helper.make_tensor_value_info("features", f32, [1, 1, 2 * NF + 4]),
     helper.make_tensor_value_info("hidden_0", f32, [1, 1, 128]),
     helper.make_tensor_value_info("hidden_1", f32, [1, 1, 128])],
    [helper.make_tensor_value_info("prediction", f32, [1, 1, 2]),
     helper.make_tensor_value_info("next_hidden_0", f32, [1, 1, 128]),
     helper.make_tensor_value_info("next_hidden_1", f32, [1, 1, 128])],
    inits)
out = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=m.ir_version)
onnx.checker.check_model(out)
onnx.save(out, dst)
print("attrs", [(a.name, helper.get_attribute_value(a)) for a in grus[0].attribute])
print("saved", dst)
