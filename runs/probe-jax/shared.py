"""Timing probe: two distinct-weight 2xH GRU members in one lean graph, with an optional low-rank input
projection (x @ [P1|P2] -> Split), vs one 2x128 member. Random weights. build (train image) / time (infer image)."""
import os, sys, time
import numpy as np
D = "/cluster/home/martnal/WunderFund/runs/probe-jax/shared"
NIN = 227
CFGS = [("one_h128", 1, 128, None), ("shared1_k2", 2, 128, "S"), ("shared1_k3", 3, 128, "S"), ("pair_h96", 2, 96, None)]
rng = np.random.default_rng(0)
r = lambda *s: (rng.standard_normal(s) * 0.05).astype(np.float32)


def build():
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    os.makedirs(D, exist_ok=True)
    vi = lambda n, s: helper.make_tensor_value_info(n, TensorProto.FLOAT, s)
    for name, K, H, rk in CFGS:
        inits, nodes = {}, []
        ins, outs = [vi("x", [1, 1, NIN])], [vi("prediction", [1, 2])]
        if rk and rk != "S":
            inits["P"] = r(NIN, K * rk)
            nodes.append(helper.make_node("MatMul", ["x", "P"], ["z"]))
            if K > 1:
                inits["split"] = np.array([rk] * K, np.int64)
                nodes.append(helper.make_node("Split", ["z", "split"], [f"z{m}" for m in range(K)], axis=2))
            src = [f"z{m}" for m in range(K)] if K > 1 else ["z"]
            nin = rk
        else:
            src, nin = ["x"] * K, NIN
        heads = []
        if rk == "S":  # one shared layer-1 GRU feeding K layer-2 GRUs
            src, nin = ["x"], NIN
            inits.update({"W00": r(1, 3 * H, NIN), "R00": r(1, 3 * H, H), "B00": np.zeros((1, 6 * H), np.float32)})
            nodes.append(helper.make_node("GRU", ["x", "W00", "R00", "B00", "", "h00"], ["", "nh00"], hidden_size=H, linear_before_reset=1))
            ins.append(vi("h00", [1, 1, H])); outs.append(vi("nh00", [1, 1, H]))
            for m in range(K):
                inits.update({f"W{m}1": r(1, 3 * H, H), f"R{m}1": r(1, 3 * H, H), f"B{m}1": np.zeros((1, 6 * H), np.float32)})
                nodes.append(helper.make_node("GRU", ["nh00", f"W{m}1", f"R{m}1", f"B{m}1", "", f"h{m}1"], ["", f"nh{m}1"], hidden_size=H, linear_before_reset=1))
                ins.append(vi(f"h{m}1", [1, 1, H])); outs.append(vi(f"nh{m}1", [1, 1, H])); heads.append(f"nh{m}1")
        for m in range(K if rk != "S" else 0):
            x = src[m]
            for l in range(2):
                ni = nin if l == 0 else H
                inits.update({f"W{m}{l}": r(1, 3 * H, ni), f"R{m}{l}": r(1, 3 * H, H), f"B{m}{l}": np.zeros((1, 6 * H), np.float32)})
                nodes.append(helper.make_node("GRU", [x, f"W{m}{l}", f"R{m}{l}", f"B{m}{l}", "", f"h{m}{l}"], ["", f"nh{m}{l}"],
                                              hidden_size=H, linear_before_reset=1))
                ins.append(vi(f"h{m}{l}", [1, 1, H])); outs.append(vi(f"nh{m}{l}", [1, 1, H])); x = f"nh{m}{l}"
            heads.append(x)
        if K > 1:
            nodes.append(helper.make_node("Concat", heads, ["hc"], axis=2)); hx = "hc"
        else:
            hx = heads[0]
        inits["shp"] = np.array([1, K * H], np.int64); inits["Wh"] = r(K * H, 2)
        nodes += [helper.make_node("Reshape", [hx, "shp"], ["flat"]), helper.make_node("MatMul", ["flat", "Wh"], ["prediction"])]
        g = helper.make_graph(nodes, name, ins, outs, [numpy_helper.from_array(v, k) for k, v in inits.items()])
        m_ = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        onnx.checker.check_model(m_); onnx.save(m_, f"{D}/{name}.onnx")
    print("built")


def timeit():
    import onnxruntime as ort
    S, res = {}, {c[0]: [] for c in CFGS}
    for name, *_ in CFGS:
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        s = ort.InferenceSession(f"{D}/{name}.onnx", sess_options=o, providers=["CPUExecutionProvider"])
        io, keep = s.io_binding(), []
        for i in s.get_inputs():
            a = (np.random.rand(*i.shape) * 0.1).astype(np.float32); v = ort.OrtValue.ortvalue_from_numpy(a)
            keep.append((a, v)); io.bind_ortvalue_input(i.name, v)
        for i in s.get_outputs():
            a = np.zeros(i.shape, np.float32); v = ort.OrtValue.ortvalue_from_numpy(a)
            keep.append((a, v)); io.bind_ortvalue_output(i.name, v)
        S[name] = (s, io, keep)
    N = 20000
    names = [c[0] for c in CFGS]
    for rep in range(4):
        for n in (names if rep % 2 == 0 else names[::-1]):
            s, io, _ = S[n]; t = time.perf_counter()
            for _ in range(N): s.run_with_iobinding(io)
            res[n].append(1e6 * (time.perf_counter() - t) / N)
    for n in names:
        print(f"{n:16s} {np.median(res[n]):7.2f} us/row  {os.path.getsize(f'{D}/{n}.onnx') / 2**20:.2f} MB")


build() if sys.argv[1] == "build" else timeit()
