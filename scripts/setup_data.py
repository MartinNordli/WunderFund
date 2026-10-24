"""One-time setup: freeze splits, build data/dev/ and seal labels into SECURE_DIR.

Run once, before the sandbox is enabled, inside envs/train.sif with SECURE_DIR bound:
  apptainer exec --containall --no-mount bind-paths --bind $REPO --bind $SECURE \
      envs/train.sif python scripts/setup_data.py --repo $REPO --secure $SECURE

Design (competition card + docs/protocol.md section 4):
  vault  = all official valid sequences, scored with their is_scored mask (labels sealed)
  search = 10% of train sequences, random, seeded (labels sealed)
  train  = remaining train sequences (labels visible), with K=5 sequence-level OOF folds
Every array is indexed [sequence, step, ...] in the order of the corresponding *_ids.npy.
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SEQ_LEN, WARMUP, NF = 20_000, 99, 112
FEATURES = [f"i{i}_{g}{j}" for i in range(2)
            for g, n in [("p", 22), ("v", 22), ("dp", 4), ("dv", 4)] for j in range(n)]
FEATURES += [f"a{i}" for i in range(8)]
SPLIT_SEED, SEARCH_FRAC, K_FOLDS = 20261024, 0.10, 5


def group_ids(path):
    pf = pq.ParquetFile(path)
    ids = []
    for g in range(pf.num_row_groups):
        md = pf.metadata.row_group(g)
        assert md.num_rows == SEQ_LEN, (path, g, md.num_rows)
        s = pf.read_row_group(g, columns=["seq_ix"]).column(0).to_numpy()
        assert (s == s[0]).all(), (path, g)
        ids.append(int(s[0]))
    assert len(set(ids)) == len(ids), "duplicate seq_ix"
    return pf.schema_arrow.names, np.array(ids, dtype=np.int64)


def convert(task):
    """Copy row groups `groups` of `src` into memmaps at rows `dst_rows`."""
    src, groups, dst_rows, outs, has_mask = task
    pf = pq.ParquetFile(src)
    mm = {k: np.load(v, mmap_mode="r+") for k, v in outs.items()}
    nan_counts = np.zeros(NF, dtype=np.int64)
    for g, r in zip(groups, dst_rows):
        t = pf.read_row_group(g, use_threads=False)
        assert np.array_equal(t["step_in_seq"].to_numpy(), np.arange(SEQ_LEN))
        need = t["need_prediction"].to_numpy().astype(bool)
        assert np.array_equal(need, np.arange(SEQ_LEN) >= WARMUP)
        X = np.column_stack([t[c].to_numpy() for c in FEATURES]).astype(np.float32)
        nan_counts += (~np.isfinite(X)).sum(0)
        mm["X"][r] = X
        if "y" in mm:
            mm["y"][r] = np.column_stack([t["t0"].to_numpy(), t["t1"].to_numpy()]).astype(np.float32)
        if has_mask and "mask" in mm:
            mm["mask"][r] = t["is_scored"].to_numpy().astype(bool)
    for a in mm.values():
        a.flush()
    return nan_counts


def alloc(path, shape, dtype):
    a = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    del a
    return str(path)


def run_convert(src, groups, outs, has_mask, workers):
    rows = np.arange(len(groups))
    chunks = np.array_split(rows, workers * 8)
    tasks = [(src, [groups[i] for i in c], list(c), outs, has_mask) for c in chunks if len(c)]
    with Pool(workers) as pool:
        nans = sum(pool.map(convert, tasks))
    return nans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--secure", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    repo, secure = Path(a.repo), Path(a.secure)
    raw = secure / "raw" / "wnn_connectome_starterpack" / "datasets"
    dev, splits, lab = repo / "data" / "dev", repo / "data" / "splits", secure / "labels"
    for d in (dev, splits, lab):
        d.mkdir(parents=True, exist_ok=True)

    tr_cols, tr_ids = group_ids(raw / "train.parquet")
    va_cols, va_ids = group_ids(raw / "valid.parquet")
    assert tr_cols == ["seq_ix", "step_in_seq", "need_prediction", *FEATURES, "t0", "t1"]
    assert va_cols == ["seq_ix", "step_in_seq", "need_prediction", "is_scored", *FEATURES, "t0", "t1"]
    assert not set(tr_ids) & set(va_ids), "train/valid seq_ix overlap"
    print(f"train seqs {len(tr_ids)}, valid seqs {len(va_ids)}", flush=True)

    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(tr_ids))
    n_search = int(round(SEARCH_FRAC * len(tr_ids)))
    search_g = np.sort(perm[:n_search])
    train_g = np.sort(perm[n_search:])
    folds = rng.permutation(np.arange(len(train_g)) % K_FOLDS)

    split = {
        "version": 1, "seed": SPLIT_SEED, "search_frac": SEARCH_FRAC, "k_folds": K_FOLDS,
        "train_ids": tr_ids[train_g].tolist(), "search_ids": tr_ids[search_g].tolist(),
        "vault_ids": va_ids.tolist(),
        "train_fold": folds.tolist(),  # fold of train_ids[i]
        "note": "search/train = random sequence-level split of train.parquet; vault = official valid.",
    }
    (splits / "split_v1.json").write_text(json.dumps(split))

    np.save(dev / "train_ids.npy", tr_ids[train_g])
    np.save(dev / "train_folds.npy", folds.astype(np.int8))
    np.save(dev / "search_ids.npy", tr_ids[search_g])
    np.save(dev / "vault_ids.npy", va_ids)
    np.save(lab / "search_ids.npy", tr_ids[search_g])
    np.save(lab / "vault_ids.npy", va_ids)

    report = {}
    # train split: features + labels in dev
    outs = {"X": alloc(dev / "train_X.npy", (len(train_g), SEQ_LEN, NF), np.float32),
            "y": alloc(dev / "train_y.npy", (len(train_g), SEQ_LEN, 2), np.float32)}
    report["train_nan"] = run_convert(str(raw / "train.parquet"), train_g.tolist(), outs, False, a.workers).tolist()
    print("train done", flush=True)
    # search: features in dev, labels sealed
    outs = {"X": alloc(dev / "search_X.npy", (len(search_g), SEQ_LEN, NF), np.float32),
            "y": alloc(lab / "search_y.npy", (len(search_g), SEQ_LEN, 2), np.float32)}
    report["search_nan"] = run_convert(str(raw / "train.parquet"), search_g.tolist(), outs, False, a.workers).tolist()
    print("search done", flush=True)
    # vault: features + public is_scored mask in dev, labels sealed (mask also kept sealed copy)
    outs = {"X": alloc(dev / "vault_X.npy", (len(va_ids), SEQ_LEN, NF), np.float32),
            "y": alloc(lab / "vault_y.npy", (len(va_ids), SEQ_LEN, 2), np.float32),
            "mask": alloc(lab / "vault_mask.npy", (len(va_ids), SEQ_LEN), np.bool_)}
    report["vault_nan"] = run_convert(str(raw / "valid.parquet"), list(range(len(va_ids))), outs, True, a.workers).tolist()
    print("vault done", flush=True)

    meta = {"seq_len": SEQ_LEN, "warmup": WARMUP, "n_features": NF, "features": FEATURES,
            "targets": ["t0", "t1"], "split_version": 1,
            "files": {"train_X": [len(train_g), SEQ_LEN, NF], "train_y": [len(train_g), SEQ_LEN, 2],
                      "search_X": [len(search_g), SEQ_LEN, NF], "vault_X": [len(va_ids), SEQ_LEN, NF]},
            "nonfinite_feature_counts": {k: int(np.sum(v)) for k, v in report.items()}}
    (dev / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["nonfinite_feature_counts"]), flush=True)


if __name__ == "__main__":
    main()
