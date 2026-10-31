"""Timing probe for e-1/e-5: one stock 2x128 ORT GRU core run at batch K (shared weights), random weights.
build (train image, needs onnx) / time (infer image, pinned). Tail: Reshape [1,K*128] -> MatMul [K*128,2]."""
import os, sys, time
import numpy as np
D = "/cluster/home/martnal/WunderFund/runs/probe-jax/batchk"
NIN, H, KS = 227, 128, (1, 2, 4, 8)
rng = np.random.default_rng(0)
r = lambda *s: (rng.standard_normal(s) * 0.05).astype(np.float32)


def build():
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    os.makedirs(D, exist_ok=True)
    vi = lambda n, s: helper.make_tensor_value_info(n, TensorProto.FLOAT, s)
    for K in KS:
        inits = {"W0": r(1, 3 * H, NIN), "R0": r(1, 3 * H, H), "B0": np.zeros((1, 6 * H), np.float32),
                 "W1": r(1, 3 * H, H), "R1": r(1, 3 * H, H), "B1": np.zeros((1, 6 * H), np.float32),
                 "s2": (1 + r(1, K, H)), "shp": np.array([1, K * H], np.int64), "Wh": r(K * H, 2)}
        nodes = [helper.make_node("GRU", ["x", "W0", "R0", "B0", "", "h0"], ["", "nh0"], hidden_size=H, linear_before_reset=1),
                 helper.make_node("Mul", ["nh0", "s2"], ["x1"]),
                 helper.make_node("GRU", ["x1", "W1", "R1", "B1", "", "h1"], ["", "nh1"], hidden_size=H, linear_before_reset=1),
                 helper.make_node("Reshape", ["nh1", "shp"], ["flat"]),
                 helper.make_node("MatMul", ["flat", "Wh"], ["prediction"])]
        g = helper.make_graph(nodes, f"bk{K}", [vi("x", [1, K, NIN]), vi("h0", [1, K, H]), vi("h1", [1, K, H])],
                              [vi("prediction", [1, 2]), vi("nh0", [1, K, H]), vi("nh1", [1, K, H])],
                              [numpy_helper.from_array(v, k) for k, v in inits.items()])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        onnx.checker.check_model(m); onnx.save(m, f"{D}/bk{K}.onnx")
    print("built")


def timeit():
    import onnxruntime as ort
    S, res = {}, {K: [] for K in KS}
    for K in KS:
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        s = ort.InferenceSession(f"{D}/bk{K}.onnx", sess_options=o, providers=["CPUExecutionProvider"])
        io, keep = s.io_binding(), []
        for i in s.get_inputs():
            a = (np.random.rand(*i.shape) * 0.1).astype(np.float32); v = ort.OrtValue.ortvalue_from_numpy(a)
            keep.append((a, v)); io.bind_ortvalue_input(i.name, v)
        for i in s.get_outputs():
            a = np.zeros(i.shape, np.float32); v = ort.OrtValue.ortvalue_from_numpy(a)
            keep.append((a, v)); io.bind_ortvalue_output(i.name, v)
        S[K] = (s, io, keep)
    N = 20000
    for rep in range(4):
        for K in (KS if rep % 2 == 0 else KS[::-1]):
            s, io, _ = S[K]; t = time.perf_counter()
            for _ in range(N): s.run_with_iobinding(io)
            res[K].append(1e6 * (time.perf_counter() - t) / N)
    for K in KS:
        print(f"batch K={K}: {np.median(res[K]):7.2f} us/row (reps {', '.join(f'{x:.1f}' for x in res[K])})")


build() if sys.argv[1] == "build" else timeit()
