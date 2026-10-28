"""Lean ONNX core for gru_innov (L-8, L-14): GRU_0 -> ... -> GRU_{L-1} -> MatMul -> Add.

The torch export carries Transpose/Squeeze nodes around every GRU. With seq_len = batch = 1 the
layer-l Y_h output ([1, 1, H]) is already a valid [seq, batch, H] input for layer l+1, so those nodes
go. The event-bit input columns are remapped from EVENT_GROUPS (any order) to the contiguous cells
between their sorted boundaries, with zero weights for cells that are no group, so the solution
computes all bits with one not_equal + one logical_or.reduceat.
"""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def event_cells(groups):
    bounds = sorted({b for g in groups for b in g})
    cells = list(zip(bounds[:-1], bounds[1:]))
    for g in groups:
        assert tuple(g) in cells, f"event group {g} is not one contiguous cell of {cells}"
    return cells


def leanify(path, nf, groups):
    """Rewrite model.onnx at `path` in place; returns the constants the fast solution needs."""
    m = onnx.load(path)
    init = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    grus = [n for n in m.graph.node if n.op_type == "GRU"]
    mm = next(n for n in m.graph.node if n.op_type == "MatMul")
    add = next(n for n in m.graph.node if n.op_type == "Add")
    groups = [tuple(g) for g in groups]
    cells = event_cells(groups)
    W0 = init[grus[0].input[1]]
    assert W0.shape[-1] == 2 * nf + len(groups), W0.shape
    zero = np.zeros_like(W0[..., :1])
    cols = [W0[..., 2 * nf + groups.index(c):2 * nf + groups.index(c) + 1] if c in groups else zero
            for c in cells]
    W0 = np.concatenate([W0[..., :2 * nf], *cols], -1).astype(np.float32)

    inits, nodes, x = [], [], "features"
    for i, g in enumerate(grus):
        W = W0 if i == 0 else init[g.input[1]]
        for k, arr in zip("WRB", (W, init[g.input[2]], init[g.input[3]])):
            inits.append(numpy_helper.from_array(arr, f"{k}{i}"))
        node = helper.make_node("GRU", [x, f"W{i}", f"R{i}", f"B{i}", "", f"hidden_{i}"],
                                ["", f"next_hidden_{i}"], name=f"gru{i}")
        node.attribute.extend(g.attribute)
        nodes.append(node)
        x = f"next_hidden_{i}"
    bias = next(i for i in add.input if i in init)
    inits += [numpy_helper.from_array(init[mm.input[1]], "Wh"), numpy_helper.from_array(init[bias], "bh")]
    nodes += [helper.make_node("MatMul", [x, "Wh"], ["mm"], name="head_mm"),
              helper.make_node("Add", ["mm", "bh"], ["prediction"], name="head_add")]

    f32 = TensorProto.FLOAT
    H = [init[g.input[2]].shape[-1] for g in grus]
    n_out = init[mm.input[1]].shape[-1]
    ins = [helper.make_tensor_value_info("features", f32, [1, 1, 2 * nf + len(cells)])]
    ins += [helper.make_tensor_value_info(f"hidden_{i}", f32, [1, 1, h]) for i, h in enumerate(H)]
    outs = [helper.make_tensor_value_info("prediction", f32, [1, 1, n_out])]
    outs += [helper.make_tensor_value_info(f"next_hidden_{i}", f32, [1, 1, h]) for i, h in enumerate(H)]
    graph = helper.make_graph(nodes, "gru_innov_lean", ins, outs, inits)
    out = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=m.ir_version)
    onnx.checker.check_model(out)
    onnx.save(out, path)
    return {"event_span": [cells[0][0], cells[-1][1]], "group_starts": [a - cells[0][0] for a, _ in cells]}
