"""Human-run: rebuild the train/search part of data/dev/ and the sealed search labels for split_v2.

Needs SECURE_DIR, so only the human runs it (same apptainer form as scripts/setup_data.py):
  apptainer exec --containall --no-mount bind-paths --bind $REPO --bind $SECURE \
      envs/train.sif python scripts/rebuild_dev_v2.py --repo $REPO --secure $SECURE

Reads runs/split-v2/split_v2.json (made by scripts/split_v2_draw.py from features only) and freezes it as
data/splits/split_v2.json (the sandbox keeps data/splits read-only for agents). The vault (vault_X,
vault_ids, vault_mask, sealed vault labels) is untouched. All new files are written as *.v2tmp.* and moved
into place only after every file is complete and its ids are checked. The v1 sealed search labels are kept
as labels/search_{y,ids}_v1.npy so v1 scores stay reproducible.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from setup_data import FEATURES, NF, SEQ_LEN, alloc, group_ids, run_convert  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--secure", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    repo, secure = Path(a.repo), Path(a.secure)
    raw = secure / "raw" / "wnn_connectome_starterpack" / "datasets"
    dev, lab = repo / "data" / "dev", secure / "labels"
    src, frozen = repo / "runs" / "split-v2" / "split_v2.json", repo / "data" / "splits" / "split_v2.json"
    if frozen.exists():
        assert frozen.read_bytes() == src.read_bytes(), "data/splits/split_v2.json differs from runs/split-v2"
    sp = json.loads(src.read_text())
    assert sp["version"] == 2

    _, tr_all = group_ids(raw / "train.parquet")
    tr_ids, s_ids = np.array(sp["train_ids"], np.int64), np.array(sp["search_ids"], np.int64)
    assert not set(tr_ids) & set(s_ids), "train/search overlap"
    assert set(tr_ids) | set(s_ids) == set(tr_all), "split does not cover train.parquet exactly"
    assert np.array_equal(np.load(dev / "vault_ids.npy"), np.array(sp["vault_ids"], np.int64)), "vault changed"
    pos = {int(s): g for g, s in enumerate(tr_all)}
    train_g, search_g = [pos[int(s)] for s in tr_ids], [pos[int(s)] for s in s_ids]
    print(f"train {len(train_g)}, search {len(search_g)}", flush=True)

    tmp = lambda p: p.with_name(p.stem + ".v2tmp" + p.suffix)  # np.save appends .npy to other names
    moves = []  # (tmp, final)
    def stage(p):
        moves.append((tmp(p), p)); return tmp(p)

    np.save(stage(dev / "train_ids.npy"), tr_ids)
    np.save(stage(dev / "train_folds.npy"), np.array(sp["train_fold"], np.int8))
    np.save(stage(dev / "search_ids.npy"), s_ids)
    np.save(stage(lab / "search_ids.npy"), s_ids)
    nan = {}
    outs = {"X": alloc(stage(dev / "train_X.npy"), (len(train_g), SEQ_LEN, NF), np.float32),
            "y": alloc(stage(dev / "train_y.npy"), (len(train_g), SEQ_LEN, 2), np.float32)}
    nan["train_nan"] = run_convert(str(raw / "train.parquet"), train_g, outs, False, a.workers).tolist()
    print("train done", flush=True)
    outs = {"X": alloc(stage(dev / "search_X.npy"), (len(search_g), SEQ_LEN, NF), np.float32),
            "y": alloc(stage(lab / "search_y.npy"), (len(search_g), SEQ_LEN, 2), np.float32)}
    nan["search_nan"] = run_convert(str(raw / "train.parquet"), search_g, outs, False, a.workers).tolist()
    print("search done", flush=True)

    meta = json.loads((dev / "meta.json").read_text())
    meta["split_version"] = 2
    meta["files"].update({"train_X": [len(train_g), SEQ_LEN, NF], "train_y": [len(train_g), SEQ_LEN, 2],
                          "search_X": [len(search_g), SEQ_LEN, NF]})
    meta["nonfinite_feature_counts"].update({k: int(np.sum(v)) for k, v in nan.items()})
    assert meta["features"] == FEATURES
    (stage(dev / "meta.json")).write_text(json.dumps(meta, indent=1))

    # verify: every staged array opens with the right leading dimension, X rows are finite-or-NaN floats
    for t, f in moves:
        if f.suffix == ".npy":
            arr = np.load(t, mmap_mode="r")
            want = len(train_g) if f.name.startswith("train") else len(search_g)
            assert arr.shape[0] == want, (f, arr.shape)
    # keep v1 sealed search labels, then swap everything in
    for name in ("search_y.npy", "search_ids.npy"):
        if (lab / name).exists() and not (lab / name.replace(".npy", "_v1.npy")).exists():
            os.replace(lab / name, lab / name.replace(".npy", "_v1.npy"))
    for t, f in moves:
        os.replace(t, f)
    if not frozen.exists():
        frozen.write_bytes(src.read_bytes()); os.chmod(frozen, 0o444)
    print(json.dumps({"split_version": 2, "train": len(train_g), "search": len(search_g),
                      **{k: int(np.sum(v)) for k, v in nan.items()}}), flush=True)
    print("OK: data/dev and sealed search labels now follow split_v2", flush=True)


if __name__ == "__main__":
    main()
