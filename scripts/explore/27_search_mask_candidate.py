"""Build a candidate search is_scored mask from the vault-fitted mask emulator g (26_mask_emulate.py).

  python scripts/explore/27_search_mask_candidate.py [A|B]   (default A = raw features only)

For every search sequence and required row: g = P(is_scored | features) (feature set A; set B also uses the
baseline-GRU search predictions). The candidate mask is ONE Bernoulli(g) draw with a fixed seed (2701), so the
selected rows follow the same feature-conditional distribution as the official vault mask; warm-up steps
(< 99) are False. Writes (never eval/search_mask.npy):
  $WF_RUN_DIR/search_mask_candidate.npy     bool [1070, 20000]
  $WF_RUN_DIR/search_mask_candidate_p.npy   float16 [1070, 20000] g itself (0 on warm-up), for soft weighting
  $WF_RUN_DIR/search_mask_candidate.json    summary stats (share, per-seq share quantiles, run lengths, by step)
"""
import importlib.util, json, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np

REPO = os.environ.get("WF_REPO", ".")
D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
spec = importlib.util.spec_from_file_location("emu", f"{REPO}/scripts/explore/26_mask_emulate.py")
emu = importlib.util.module_from_spec(spec); spec.loader.exec_module(emu)
SET = sys.argv[1] if len(sys.argv) > 1 else "A"
SUF = "" if SET == "A" else f"_{SET}"   # set B files get a _B suffix
t_ = time.time()


def rows(i):
    X = np.load(f"{D}/search_X.npy", mmap_mode="r")
    P = np.load(f"{emu.GRU}/preds/search.npy", mmap_mode="r")
    A, Bx = emu.feats(np.asarray(X[i]), np.asarray(P[i]).astype(np.float32))
    return A[99:] if SET == "A" else np.hstack([A[99:], Bx[99:]])


if __name__ == "__main__":
    import lightgbm as lgb
    g = pickle.load(open(f"{OUT}/mask_g.pkl", "rb"))
    bst = lgb.Booster(model_str=g["models"][SET])
    n = np.load(f"{D}/search_X.npy", mmap_mode="r").shape[0]
    Pm = np.zeros((n, 20000), np.float16)
    for c0 in range(0, n, 32):
        chunk = list(range(c0, min(n, c0 + 32)))
        with Pool(4) as pool:
            parts = pool.map(rows, chunk)
        for i, Z in zip(chunk, parts):
            Pm[i, 99:] = bst.predict(Z, num_threads=4)
        print("chunk", c0, time.time() - t_, flush=True)
    M = np.random.default_rng(2701).random(Pm.shape) < Pm.astype(np.float32)
    M[:, :99] = False
    np.save(f"{OUT}/search_mask_candidate{SUF}.npy", M)
    np.save(f"{OUT}/search_mask_candidate{SUF}_p.npy", Pm)
    sh = M[:, 99:].mean(1)
    runs = []
    for i in range(n):
        d = np.diff(np.r_[0, M[i].astype(np.int8), 0]); runs += list(np.where(d == -1)[0] - np.where(d == 1)[0])
    Vm = np.load(f"{D}/vault_mask.npy", mmap_mode="r")
    res = {"feature_set": SET, "seed": 2701, "shape": list(M.shape), "n_scored": int(M.sum()), "share_required": round(float(M[:, 99:].mean()), 4),
           "expected_share_sum_g": round(float(Pm[:, 99:].astype(np.float64).mean()), 4),
           "vault_official_share": round(3528273 / 37274573, 4),
           "per_seq_share_q": dict(zip(["0", "5", "25", "50", "75", "95", "100"], np.quantile(sh, [0, .05, .25, .5, .75, .95, 1]).round(4).tolist())),
           "vault_per_seq_share_q": dict(zip(["0", "5", "25", "50", "75", "95", "100"], np.quantile(np.asarray(Vm[:, 99:]).mean(1), [0, .05, .25, .5, .75, .95, 1]).round(4).tolist())),
           "run_len_q": dict(zip(["50", "95", "99"], np.quantile(runs, [.5, .95, .99]).tolist())),
           "share_by_step_block_2000": [round(float(M[:, a:a + 2000].mean()), 4) for a in range(0, 20000, 2000)],
           "steps_lt_99_any": bool(M[:, :99].any())}
    json.dump(res, open(f"{OUT}/search_mask_candidate{SUF}.json", "w"), indent=1)
    print(json.dumps(res, indent=1)); print("elapsed", time.time() - t_)
