"""Lean ONNX core for gru_innov (L-8, L-14): [MatMul P ->] GRU_0 -> ... -> GRU_{L-1} -> MatMul -> Add.
(The optional leading MatMul is the low-rank input projection of proj_rank models, tuned-lr112-1.)

The torch export carries Transpose/Squeeze nodes around every GRU. With seq_len = batch = 1 the
layer-l Y_h output ([1, 1, H]) is already a valid [seq, batch, H] input for layer l+1, so those nodes
go. The event-bit input columns are remapped from EVENT_GROUPS (any order) to the contiguous cells
between their sorted boundaries, with zero weights for cells that are no group, so the solution
computes all bits with one not_equal + one logical_or.reduceat. pack() puts several such cores
(seed ensembles sharing the input constants) into one graph with a mean head, so the front-end and
the ORT call overhead are paid once per row.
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


def read_core(path, nf, groups):
    """Torch-exported gru_innov core -> (layers [(W, R, B, attrs)], Wh, bh, ir_version), with the
    first-layer event-bit columns remapped to event_cells(groups)."""
    m = onnx.load(path)
    init = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    grus = [n for n in m.graph.node if n.op_type == "GRU"]
    mms = [n for n in m.graph.node if n.op_type == "MatMul"]
    pm = next((n for n in mms if n.input[0] == "features"), None)  # optional low-rank input projection
    mm = next(n for n in mms if n is not pm)
    add = next(n for n in m.graph.node if n.op_type == "Add")
    groups = [tuple(g) for g in groups]
    cells = event_cells(groups)

    def remap(A):  # input-feature axis last: event-bit columns -> event cells (zeros for non-groups)
        assert A.shape[-1] == 2 * nf + len(groups), A.shape
        zero = np.zeros_like(A[..., :1])
        cols = [A[..., 2 * nf + groups.index(c):2 * nf + groups.index(c) + 1] if c in groups else zero
                for c in cells]
        return np.concatenate([A[..., :2 * nf], *cols], -1).astype(np.float32)

    W0 = init[grus[0].input[1]]
    P = None
    if pm is None:
        W0 = remap(W0)
    else:  # P is [n_in, r] (MatMul orientation): remap its rows, layer-0 W stays [.., 3H, r]
        P = np.ascontiguousarray(remap(init[pm.input[1]].T).T)
    layers = [(W0 if i == 0 else init[g.input[1]], init[g.input[2]], init[g.input[3]], list(g.attribute))
              for i, g in enumerate(grus)]
    bias = next(i for i in add.input if i in init)
    return layers, init[mm.input[1]], init[bias], m.ir_version, P


def build_graph(cores, n_in, ir_version=8):
    """One graph running every core on the shared `features` input; prediction = mean of the heads,
    folded into one MatMul over the concatenated last hidden states. States are hidden_0..hidden_{n-1}
    in core-major order."""
    f32 = TensorProto.FLOAT
    inits, nodes, ins, outs, last = [], [], [], [], []
    j = 0
    for c, (layers, _, _, _, P) in enumerate(cores):
        x = "features"
        if P is not None:  # [1, 1, n_in] x [n_in, r] -> [1, 1, r], a valid [seq, batch, r] GRU input
            inits.append(numpy_helper.from_array(np.asarray(P, np.float32), f"P{c}"))
            nodes.append(helper.make_node("MatMul", [x, f"P{c}"], [f"proj{c}"], name=f"proj{c}"))
            x = f"proj{c}"
        for W, R, B, attrs in layers:
            for k, arr in zip("WRB", (W, R, B)):
                inits.append(numpy_helper.from_array(np.asarray(arr, np.float32), f"{k}{j}"))
            node = helper.make_node("GRU", [x, f"W{j}", f"R{j}", f"B{j}", "", f"hidden_{j}"],
                                    ["", f"next_hidden_{j}"], name=f"gru{j}")
            node.attribute.extend(attrs)
            nodes.append(node)
            h = R.shape[-1]
            ins.append(helper.make_tensor_value_info(f"hidden_{j}", f32, [1, 1, h]))
            outs.append(helper.make_tensor_value_info(f"next_hidden_{j}", f32, [1, 1, h]))
            x = f"next_hidden_{j}"
            j += 1
        last.append(x)
    Wh = np.concatenate([c[1] for c in cores], 0) / len(cores)
    bh = np.mean([c[2] for c in cores], 0)
    inits += [numpy_helper.from_array(Wh.astype(np.float32), "Wh"), numpy_helper.from_array(bh.astype(np.float32), "bh")]
    if len(last) > 1:
        nodes.append(helper.make_node("Concat", last, ["hcat"], axis=-1, name="head_cat"))
        last = ["hcat"]
    nodes += [helper.make_node("MatMul", [last[0], "Wh"], ["mm"], name="head_mm"),
              helper.make_node("Add", ["mm", "bh"], ["prediction"], name="head_add")]
    ins.insert(0, helper.make_tensor_value_info("features", f32, [1, 1, n_in]))
    outs.insert(0, helper.make_tensor_value_info("prediction", f32, [1, 1, Wh.shape[-1]]))
    graph = helper.make_graph(nodes, "gru_innov_lean", ins, outs, inits)
    out = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=ir_version)
    onnx.checker.check_model(out)
    return out


def pack(srcs, dst, nf, groups):
    """Lean core of one or more torch-exported gru_innov models (same input constants) at dst;
    returns the constants the fast solution needs."""
    cells = event_cells([tuple(g) for g in groups])
    cores = [read_core(p, nf, groups) for p in srcs]
    onnx.save(build_graph(cores, 2 * nf + len(cells), cores[0][3]), dst)
    return {"event_span": [cells[0][0], cells[-1][1]], "group_starts": [a - cells[0][0] for a, _ in cells]}


def leanify(path, nf, groups):
    """Rewrite model.onnx at `path` in place; returns the constants the fast solution needs."""
    return pack([path], path, nf, groups)


def main():
    """Seed-ensemble submission + averaged preds from finished gru_innov runs (same input constants):
    python -m src.fast_innov --out runs/<id> runs/<a> runs/<b> ..."""
    import argparse
    import json
    import shutil
    from pathlib import Path
    from .models.gru_innov import EVENT_GROUPS, NF
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    runs, out = [Path(r) for r in a.runs], Path(a.out)
    consts = [json.loads((r / "submission" / "input_constants.json").read_text()) for r in runs]
    assert all(c == consts[0] for c in consts), "input constants differ: the cores cannot share a front-end"
    sub = out / "submission"
    sub.mkdir(parents=True, exist_ok=True)
    k = consts[0]
    k.update(pack([str(r / "submission" / "model.onnx") for r in runs], str(sub / "model.onnx"), NF,
                  list(EVENT_GROUPS)))
    (sub / "input_constants.json").write_text(json.dumps(k))
    shutil.copy(Path(__file__).with_name("solution_innov_fast.py"), sub / "solution.py")
    (out / "preds").mkdir(exist_ok=True)
    for split in ("search", "vault"):
        p = np.mean([np.load(r / "preds" / f"{split}.npy") for r in runs], 0).astype(np.float32)
        np.save(out / "preds" / f"{split}.npy", p)
    print("packed", len(runs), "cores ->", sub)


if __name__ == "__main__":
    main()
