"""Timing-only probes from the round-2 brief: int8 LSTM (C1), low-rank input projection (C2),
bidirectional packing of two GRU members (A3). Random weights. build (train image) / time (infer image)."""
import os, sys, time
import numpy as np
D = "/cluster/home/martnal/WunderFund/runs/speed-1/menu2"
NIN = 228
rng = np.random.default_rng(0)
r = lambda *s: (rng.standard_normal(s) * 0.05).astype(np.float32)

def build():
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    from onnxruntime.quantization import quantize_dynamic, QuantType
    os.makedirs(D, exist_ok=True)
    f32 = TensorProto.FLOAT
    vi = lambda n, s: helper.make_tensor_value_info(n, f32, s)
    def save(name, nodes, inits, ins, outs):
        g = helper.make_graph(nodes, name, ins, outs, [numpy_helper.from_array(v, k) for k, v in inits.items()])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)], ir_version=8)
        onnx.checker.check_model(m); onnx.save(m, f"{D}/{name}.onnx")
    # C1: 2-layer LSTM, fp32 and dynamic int8
    for H in (128, 192, 256):
        inits, nodes, x = {}, [], "features"
        ins, outs = [vi("features", [1, 1, NIN])], [vi("prediction", [1, 1, 2])]
        for l in range(2):
            nin = NIN if l == 0 else H
            inits.update({f"W{l}": r(1, 4 * H, nin), f"R{l}": r(1, 4 * H, H), f"B{l}": np.zeros((1, 8 * H), np.float32)})
            nodes.append(helper.make_node("LSTM", [x, f"W{l}", f"R{l}", f"B{l}", "", f"h{l}", f"c{l}"],
                                          [f"y{l}", f"nh{l}", f"nc{l}"], hidden_size=H, name=f"lstm{l}"))
            ins += [vi(f"h{l}", [1, 1, H]), vi(f"c{l}", [1, 1, H])]
            outs += [vi(f"nh{l}", [1, 1, H]), vi(f"nc{l}", [1, 1, H])]
            x = f"nh{l}"
        inits.update(Wh=r(H, 2), bh=np.zeros(2, np.float32))
        nodes += [helper.make_node("MatMul", [x, "Wh"], ["mm"]), helper.make_node("Add", ["mm", "bh"], ["prediction"])]
        save(f"lstm_h{H}", nodes, inits, ins, outs)
        quantize_dynamic(f"{D}/lstm_h{H}.onnx", f"{D}/lstm_h{H}_q8.onnx", weight_type=QuantType.QInt8,
                         op_types_to_quantize=["LSTM", "MatMul"])
    # C2: low-rank input projection -> 2xH GRU
    for H, rk in ((160, 64), (192, 64), (192, 96), (224, 64)):
        inits = {"P": r(NIN, rk)}
        nodes = [helper.make_node("MatMul", ["features", "P"], ["z"])]
        ins, outs, x = [vi("features", [1, 1, NIN])], [vi("prediction", [1, 1, 2])], "z"
        for l in range(2):
            nin = rk if l == 0 else H
            inits.update({f"W{l}": r(1, 3 * H, nin), f"R{l}": r(1, 3 * H, H), f"B{l}": np.zeros((1, 6 * H), np.float32)})
            nodes.append(helper.make_node("GRU", [x, f"W{l}", f"R{l}", f"B{l}", "", f"h{l}"], ["", f"nh{l}"],
                                          hidden_size=H, linear_before_reset=1, name=f"gru{l}"))
            ins.append(vi(f"h{l}", [1, 1, H])); outs.append(vi(f"nh{l}", [1, 1, H])); x = f"nh{l}"
        inits.update(Wh=r(H, 2), bh=np.zeros(2, np.float32))
        nodes += [helper.make_node("MatMul", [x, "Wh"], ["mm"]), helper.make_node("Add", ["mm", "bh"], ["prediction"])]
        save(f"lowrank_h{H}_r{rk}", nodes, inits, ins, outs)
    # A3: two members packed as one bidirectional GRU per layer (block-diagonal layer 2)
    for H in (96, 128):
        W1 = r(2, 3 * H, 2 * H); W1[0, :, H:] = 0; W1[1, :, :H] = 0
        inits = {"W0": r(2, 3 * H, NIN), "R0": r(2, 3 * H, H), "B0": np.zeros((2, 6 * H), np.float32),
                 "W1": W1, "R1": r(2, 3 * H, H), "B1": np.zeros((2, 6 * H), np.float32),
                 "shp": np.array([1, 1, 2 * H], np.int64), "Wh": r(2 * H, 2), "bh": np.zeros(2, np.float32)}
        inits["shp"] = inits["shp"]
        nodes = [helper.make_node("GRU", ["features", "W0", "R0", "B0", "", "h0"], ["", "nh0"], hidden_size=H,
                                  linear_before_reset=1, direction="bidirectional"),
                 helper.make_node("Reshape", ["nh0", "shp"], ["x1"]),
                 helper.make_node("GRU", ["x1", "W1", "R1", "B1", "", "h1"], ["", "nh1"], hidden_size=H,
                                  linear_before_reset=1, direction="bidirectional"),
                 helper.make_node("Reshape", ["nh1", "shp"], ["x2"]),
                 helper.make_node("MatMul", ["x2", "Wh"], ["mm"]), helper.make_node("Add", ["mm", "bh"], ["prediction"])]
        g_in = [vi("features", [1, 1, NIN]), vi("h0", [2, 1, H]), vi("h1", [2, 1, H])]
        g_out = [vi("prediction", [1, 1, 2]), vi("nh0", [2, 1, H]), vi("nh1", [2, 1, H])]
        g = helper.make_graph(nodes, "bidi", g_in, g_out,
                              [numpy_helper.from_array(v, k) for k, v in inits.items()])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        onnx.checker.check_model(m); onnx.save(m, f"{D}/bidi2_h{H}.onnx")
    print("built", sorted(os.listdir(D)))

def timeit():
    import onnxruntime as ort
    names = sorted(f[:-5] for f in os.listdir(D) if f.endswith(".onnx"))
    S, res = {}, {n: [] for n in names}
    for n in names:
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        s = ort.InferenceSession(f"{D}/{n}.onnx", sess_options=o, providers=["CPUExecutionProvider"])
        io, keep = s.io_binding(), []
        for i in s.get_inputs():
            a = (np.random.rand(*i.shape) * 0.1).astype(np.float32); v = ort.OrtValue.ortvalue_from_numpy(a)
            keep.append((a, v)); io.bind_ortvalue_input(i.name, v)
        for i in s.get_outputs():
            a = np.zeros(i.shape, np.float32); v = ort.OrtValue.ortvalue_from_numpy(a)
            keep.append((a, v)); io.bind_ortvalue_output(i.name, v)
        S[n] = (s, io, keep)
    N = 10000
    for rep in range(4):
        for n in (names if rep % 2 == 0 else names[::-1]):
            s, io, _ = S[n]; t = time.perf_counter()
            for _ in range(N): s.run_with_iobinding(io)
            res[n].append(1e6 * (time.perf_counter() - t) / N)
    for n in names:
        print(f"{n:22s} {np.median(res[n]):7.2f} us/row  {os.path.getsize(f'{D}/{n}.onnx') / 2**20:.2f} MB")

build() if sys.argv[1] == "build" else timeit()
