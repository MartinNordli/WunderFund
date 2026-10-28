"""Re-predict the 256 internal-validation train sequences (first 256 of fold 0; never trained on by any of these
runs, used only for their best-epoch choice) with each run's ckpt/model.pt on CPU, using the frozen code of
wt/xo-gm1-sig4-1/src (commit 6a73f0a: gru + gru_innov). Read-only use of run files.
Output: $WF_RUN_DIR/val_preds_12.npy float32 [12, 256, 20000, 2] (warm-up rows 0), model order as in 30_innov_shift.py.
"""
import json, os, sys, time
import numpy as np

REPO = os.environ.get("WF_REPO", ".")
D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
sys.path.insert(0, f"{REPO}/wt/xo-gm1-sig4-1")
import torch  # noqa: E402
from src import models  # noqa: E402
from src.train import predict  # noqa: E402

torch.set_num_threads(4)
MODELS = ["baseline-gru-v2-s0", "baseline-gru-v2-s1", "baseline-gru-v2-s2",
          "rev-gm1-s0", "rev-gm1-s1", "cons-gm1-1",
          "rev-xo-s0", "rev-xo-s1", "xo-gm1-sig4-1",
          "cons-sig4-1", "cons-ep6-1", "cons-ep6-2"]
t_ = time.time()
folds = np.load(f"{D}/train_folds.npy")
val = np.where(folds == 0)[0][:256]
NQ = int(sys.argv[1]) if len(sys.argv) > 1 else 0
if NQ:
    val = val[:NQ]
X = np.load(f"{D}/train_X.npy", mmap_mode="r")
out = np.lib.format.open_memmap(f"{OUT}/val_preds_12{'_quick' if NQ else ''}.npy", mode="w+", dtype=np.float32,
                                shape=(len(MODELS), len(val), 20000, 2))
for j, m in enumerate(MODELS):
    cfg = json.load(open(f"{REPO}/runs/{m}/config.json"))
    model = models.get(cfg["model"]).build(cfg)
    model.load_state_dict(torch.load(f"{REPO}/runs/{m}/ckpt/model.pt", map_location="cpu"))
    out[j] = predict(model, X, val, batch_size=32, device="cpu")
    # parity spot check: the stored vault predictions of the same model, first vault sequence
    pv = np.asarray(np.load(f"{REPO}/runs/{m}/preds/vault.npy", mmap_mode="r")[0])
    Xv = np.load(f"{D}/vault_X.npy", mmap_mode="r")
    pc = predict(model, Xv, np.array([0]), batch_size=1, device="cpu")[0]
    print(m, cfg["model"], cfg["loss"], cfg["seed"], "parity", float(np.abs(pc - pv).max()), round(time.time() - t_), flush=True)
out.flush()
print("done", round(time.time() - t_), flush=True)
