"""Mock end-to-end test of scripts/rebuild_dev_v2.py (no real data, no SECURE_DIR).

Builds a fake repo + secure dir under $WF_RUN_DIR/mock with a 7-sequence train.parquet whose features and
targets encode (seq_ix, step), runs the rebuild twice (the second run must refuse nothing and stay
consistent), and checks every output row against the source.
Run: bin/launch split-v2-test none train python scripts/tests/test_rebuild_dev_v2.py
"""
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setup_data import FEATURES, SEQ_LEN, WARMUP  # noqa: E402

root = Path(os.environ.get("WF_RUN_DIR", "/tmp/t")) / "mock"
shutil.rmtree(root, ignore_errors=True)
repo, sec = root / "repo", root / "secure"
raw = sec / "raw" / "wnn_connectome_starterpack" / "datasets"
for d in (raw, sec / "labels", repo / "data" / "dev", repo / "data" / "splits", repo / "runs" / "split-v2"):
    d.mkdir(parents=True)
(repo / "scripts").symlink_to(Path(__file__).resolve().parents[1])

seqs = [40, 11, 7, 93, 25, 3, 58]  # row-group order != sorted order
step = np.arange(SEQ_LEN)
w = None
for s in seqs:
    cols = {"seq_ix": np.full(SEQ_LEN, s, np.int64), "step_in_seq": step.astype(np.int64),
            "need_prediction": step >= WARMUP}
    for j, f in enumerate(FEATURES):
        cols[f] = (s * 1000 + j + step * 1e-4).astype(np.float32)
    cols["t0"] = (s + step * 1e-5).astype(np.float32); cols["t1"] = (-s - step * 1e-5).astype(np.float32)
    t = pa.table(cols)
    w = w or pq.ParquetWriter(raw / "train.parquet", t.schema)
    w.write_table(t, row_group_size=SEQ_LEN)
w.close()
vault = np.array([1001, 1002], np.int64)
np.save(repo / "data/dev/vault_ids.npy", vault)
(repo / "data/dev/meta.json").write_text(json.dumps({"features": FEATURES, "files": {}, "split_version": 1,
                                                    "nonfinite_feature_counts": {"vault_nan": 0}}))
np.save(sec / "labels/search_y.npy", np.zeros(3)); np.save(sec / "labels/search_ids.npy", np.array([9]))
sp = {"version": 2, "train_ids": [3, 7, 40, 58, 93], "search_ids": [11, 25], "vault_ids": vault.tolist(),
      "train_fold": [0, 1, 2, 3, 4], "train_chain": [0, 1, 2, 3, 4], "search_chain": [5, 6]}
(repo / "runs/split-v2/split_v2.json").write_text(json.dumps(sp))

cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "rebuild_dev_v2.py"),
       "--repo", str(repo), "--secure", str(sec), "--workers", "2"]
for attempt in (1, 2):
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-500:], r.stderr[-2000:])
    assert r.returncode == 0, attempt

dev, lab = repo / "data/dev", sec / "labels"
ok = []
for name, ids, ydir in (("train", sp["train_ids"], dev), ("search", sp["search_ids"], lab)):
    X = np.load(dev / f"{name}_X.npy"); y = np.load(ydir / f"{name}_y.npy")
    assert np.array_equal(np.load(dev / f"{name}_ids.npy"), ids)
    for r_, s in enumerate(ids):
        assert np.allclose(X[r_, :, 5], s * 1000 + 5 + step * 1e-4), (name, s)
        assert np.allclose(y[r_, :, 0], s + step * 1e-5) and np.allclose(y[r_, :, 1], -s - step * 1e-5)
    ok.append(name)
assert np.array_equal(np.load(lab / "search_ids.npy"), sp["search_ids"])
assert np.array_equal(np.load(lab / "search_ids_v1.npy"), [9]), "v1 labels not kept"
assert np.array_equal(np.load(dev / "train_folds.npy"), sp["train_fold"])
assert not (dev / "search_y.npy").exists(), "search labels leaked into dev"
assert not list(dev.glob("*v2tmp*")) and not list(lab.glob("*v2tmp*"))
assert (repo / "data/splits/split_v2.json").read_bytes() == (repo / "runs/split-v2/split_v2.json").read_bytes()
m = json.loads((dev / "meta.json").read_text())
assert m["split_version"] == 2 and m["files"]["train_X"][0] == 5 and m["files"]["search_X"][0] == 2
print("PASS", ok)
shutil.rmtree(root)
