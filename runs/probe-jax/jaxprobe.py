"""Per-row cost of a K-member packed 2x128 GRU step as ONE jitted JAX call vs the ORT lean cores (random weights).
Run in the infer image (has jax via orbax-checkpoint, like the official scoring Dockerfile), pinned to one cpu.
ORT graphs come from runs/speed-1/menu (n{K}_h128_l2.onnx). Interleaved reps, median us/row."""
import os, sys, time
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np
import jax, jax.numpy as jnp
import onnxruntime as ort

REPO = "/cluster/home/martnal/WunderFund"
NIN, H, N = 228, 128, 20000
KS = [int(k) for k in (sys.argv[1].split(",") if len(sys.argv) > 1 else "1,2,3,5".split(","))]
DT = jnp.float32 if (len(sys.argv) < 3 or sys.argv[2] == "f32") else jnp.bfloat16
rng = np.random.default_rng(0)


def make_params(K):
    # layer 1: shared x -> all members' gates in one matmul; layer 2 and recurrent: block-diagonal via batched einsum
    W1 = (rng.standard_normal((NIN, K * 3 * H)) * 0.05).astype(np.float32)
    U1 = (rng.standard_normal((K, H, 3 * H)) * 0.05).astype(np.float32)
    W2 = (rng.standard_normal((K, H, 3 * H)) * 0.05).astype(np.float32)
    U2 = (rng.standard_normal((K, H, 3 * H)) * 0.05).astype(np.float32)
    b = np.zeros((4, K, 3 * H), np.float32)
    Wo = (rng.standard_normal((K, H, 2)) * 0.05).astype(np.float32)
    return [jnp.asarray(a, DT) if a.ndim > 1 and a is not b else jnp.asarray(a) for a in (W1, U1, W2, U2, b, Wo)]


def gru(gx, gh, h):
    # linear_before_reset GRU cell, gates [z, r, n]
    zx, rx, nx = jnp.split(gx, 3, -1); zh, rh, nh = jnp.split(gh, 3, -1)
    z = jax.nn.sigmoid(zx + zh); r = jax.nn.sigmoid(rx + rh)
    n = jnp.tanh(nx + r * nh)
    return (1 - z) * n + z * h


def step(p, x, h1, h2):
    W1, U1, W2, U2, b, Wo = p
    K = h1.shape[0]
    gx1 = (x.astype(DT) @ W1).astype(jnp.float32).reshape(K, 3 * H) + b[0]
    gh1 = jnp.einsum("kh,khg->kg", h1.astype(DT), U1).astype(jnp.float32) + b[1]
    h1 = gru(gx1, gh1, h1)
    gx2 = jnp.einsum("kh,khg->kg", h1.astype(DT), W2).astype(jnp.float32) + b[2]
    gh2 = jnp.einsum("kh,khg->kg", h2.astype(DT), U2).astype(jnp.float32) + b[3]
    h2 = gru(gx2, gh2, h2)
    y = jnp.einsum("kh,kho->o", h2.astype(DT), Wo).astype(jnp.float32) / K
    return y, h1, h2


res = {}
jsteps = {}
for K in KS:
    p = make_params(K)
    f = jax.jit(step)
    h1 = jnp.zeros((K, H)); h2 = jnp.zeros((K, H))
    x = np.random.rand(NIN).astype(np.float32)
    y, h1, h2 = f(p, x, h1, h2); y.block_until_ready()
    jsteps[K] = (f, p, [h1, h2])
    res[f"jax K={K}"] = []

osess = {}
for K in KS:
    path = f"{REPO}/runs/speed-1/menu/n{K}_h128_l2.onnx"
    if not os.path.exists(path):
        continue
    o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
    o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    s = ort.InferenceSession(path, sess_options=o, providers=["CPUExecutionProvider"])
    io = s.io_binding(); keep = []
    for i in s.get_inputs():
        a = np.random.rand(*i.shape).astype(np.float32) * 0.1; v = ort.OrtValue.ortvalue_from_numpy(a); keep.append((a, v))
        io.bind_ortvalue_input(i.name, v)
    for o_ in s.get_outputs():
        a = np.zeros(o_.shape, np.float32); v = ort.OrtValue.ortvalue_from_numpy(a); keep.append((a, v))
        io.bind_ortvalue_output(o_.name, v)
    osess[K] = (s, io, keep)
    res[f"ort K={K}"] = []

xs = np.random.rand(N, NIN).astype(np.float32)
for rep in range(4):
    for K in (KS if rep % 2 == 0 else KS[::-1]):
        f, p, st = jsteps[K]
        h1, h2 = st
        t = time.perf_counter()
        for i in range(N):
            y, h1, h2 = f(p, xs[i], h1, h2)
            out = np.asarray(y)  # the platform needs a host array every row
        res[f"jax K={K}"].append(1e6 * (time.perf_counter() - t) / N)
        st[0], st[1] = h1, h2
        if K in osess:
            s, io, _ = osess[K]
            t = time.perf_counter()
            for _ in range(N): s.run_with_iobinding(io)
            res[f"ort K={K}"].append(1e6 * (time.perf_counter() - t) / N)
print("jax", jax.__version__, "dtype", DT.__name__ if hasattr(DT, "__name__") else DT, "cpu", sorted(os.sched_getaffinity(0)))
for k, v in res.items():
    print(f"{k:10s} {np.median(v):7.2f} us/row  (reps {', '.join(f'{x:.1f}' for x in v)})")
