"""ORT per-row cost of lean GRU cores (random weights) vs size: pack of n cores, hidden H, layers L.
Run in the infer image with onnx unavailable -> graphs are built in the train image first (build mode)."""
import sys, time, os
import numpy as np
REPO = "/cluster/home/martnal/WunderFund"
D = REPO + "/runs/speed-1/menu"
CFGS = [(1, 128, 2), (2, 128, 2), (3, 128, 2), (1, 160, 2), (1, 192, 2), (1, 256, 2), (1, 128, 3), (2, 96, 2), (1, 96, 2)]
NIN = 228
if sys.argv[1] == "build":
    sys.path.insert(0, REPO + "/wt/speed-1")
    from onnx import helper
    import onnx
    from src.fast_innov import build_graph
    os.makedirs(D, exist_ok=True)
    rng = np.random.default_rng(0)
    attrs = None
    for n, H, L in CFGS:
        cores = []
        for _ in range(n):
            layers = []
            for l in range(L):
                nin = NIN if l == 0 else H
                at = [helper.make_attribute("hidden_size", H), helper.make_attribute("linear_before_reset", 1)]
                layers.append(((rng.standard_normal((1, 3 * H, nin)) * 0.05).astype(np.float32),
                               (rng.standard_normal((1, 3 * H, H)) * 0.05).astype(np.float32),
                               np.zeros((1, 6 * H), np.float32), at))
            cores.append((layers, (rng.standard_normal((H, 2)) * 0.05).astype(np.float32), np.zeros(2, np.float32), 8))
        onnx.save(build_graph(cores, NIN), f"{D}/n{n}_h{H}_l{L}.onnx")
    print("built")
else:
    import onnxruntime as ort
    res = {}
    sess = {}
    for n, H, L in CFGS:
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        s = ort.InferenceSession(f"{D}/n{n}_h{H}_l{L}.onnx", sess_options=o, providers=["CPUExecutionProvider"])
        io = s.io_binding(); keep = []
        for i in s.get_inputs():
            a = np.random.rand(*i.shape).astype(np.float32) * 0.1; v = ort.OrtValue.ortvalue_from_numpy(a); keep.append((a, v))
            io.bind_ortvalue_input(i.name, v)
        for o_ in s.get_outputs():
            a = np.zeros(o_.shape, np.float32); v = ort.OrtValue.ortvalue_from_numpy(a); keep.append((a, v))
            io.bind_ortvalue_output(o_.name, v)
        sess[(n, H, L)] = (s, io, keep)
        res[(n, H, L)] = []
    N = 20000
    for rep in range(4):
        for key in (CFGS if rep % 2 == 0 else CFGS[::-1]):
            s, io, _ = sess[key]
            t = time.perf_counter()
            for _ in range(N): s.run_with_iobinding(io)
            res[key].append(1e6 * (time.perf_counter() - t) / N)
    for (n, H, L), v in res.items():
        nparam = n * sum(3 * H * ((NIN if l == 0 else H) + H) for l in range(L))
        print(f"n={n} H={H} L={L}: {np.median(v):6.2f} us/row  weights {4 * nparam / 2**20:.2f} MB")
