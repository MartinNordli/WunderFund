"""Metric parity: eval/metric.py vs the official starter utils.py, on real and synthetic data.

One-off setup check (reads SECURE_DIR labels). Results go to eval/PARITY.md.
Real-data case: the organizers' baseline.onnx run row by row over the full valid set (= vault)
must reproduce the published 0.617052 WP with the official GlobalAccumulator and with ours.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "starter"))
sys.path.insert(0, str(REPO / "eval"))
import metric  # noqa: E402
import utils  # noqa: E402  (official)

SECURE = Path(sys.argv[1])
SEQ_LEN, WARMUP = 20_000, 99
out = {}

# --- real data: official baseline on the full validation set
y = np.load(SECURE / "labels" / "vault_y.npy", mmap_mode="r")
mask = np.load(SECURE / "labels" / "vault_mask.npy") & (np.arange(SEQ_LEN) >= WARMUP)[None]
p = np.load(REPO / "runs" / "official_baseline" / "preds" / "vault.npy", mmap_mode="r")
acc = utils.GlobalAccumulator()
for s in range(len(y)):
    acc.add(y[s], p[s], mask[s])
off_acc = acc.result()["weighted_pearson"]
yf, pf, mf = y.reshape(-1, 2), p.reshape(-1, 2), mask.reshape(-1)
off_ref = float(np.mean([utils.weighted_pearson(yf[mf, k], pf[mf, k]) for k in range(2)]))
ours = metric.global_wp(yf, pf, mf)
stats, _ = metric.seq_stats(yf, pf, mf, np.repeat(np.arange(len(y)), SEQ_LEN), len(y))
_, ours_stats = metric.score_from_stats(stats)
out["valid_official_baseline"] = {
    "published": 0.617052, "official_GlobalAccumulator": off_acc, "official_weighted_pearson": off_ref,
    "ours_global_wp": ours["score"], "ours_seq_stats": ours_stats, "t0": ours["t0"], "t1": ours["t1"],
    "rows_scored": ours["rows"], "abs_diff_vs_official": abs(ours["score"] - off_ref),
    "abs_diff_stats_vs_official": abs(ours_stats - off_ref)}

# --- synthetic edge cases
rng = np.random.default_rng(0)
cases = {}
def case(name, t, q):
    a, b = utils.weighted_pearson(t, q), metric.weighted_pearson(t, q)
    cases[name] = {"official": a, "ours": b, "abs_diff": abs(a - b)}
n = 100_000
t = rng.standard_normal(n).astype(np.float32) * 1.5
case("gaussian", t, (0.3 * t + rng.standard_normal(n)).astype(np.float32))
case("heavy_tails_clipped", (rng.standard_t(2, n) * 2).astype(np.float32), (rng.standard_t(2, n) * 3).astype(np.float32))
case("constant_prediction", t, np.full(n, 0.7, np.float32))
case("all_zero_target", np.zeros(n, np.float32), t)
case("many_zero_targets", np.where(rng.random(n) < 0.9, 0, t).astype(np.float32), t + rng.standard_normal(n).astype(np.float32))
case("perfect", t, t.copy())
case("negated", t, -t)
case("tiny_scale_prediction", t, (t * 1e-6).astype(np.float32))
out["synthetic"] = cases
out["synthetic_max_abs_diff"] = max(c["abs_diff"] for c in cases.values())

# --- bootstrap machinery sanity: stats-based score equals exact on random subsets
sub = rng.choice(len(y), 50, replace=False)
ex = metric.global_wp(y[sub].reshape(-1, 2), p[sub].reshape(-1, 2), mask[sub].reshape(-1))["score"]
st, _ = metric.seq_stats(y[sub].reshape(-1, 2), p[sub].reshape(-1, 2), mask[sub].reshape(-1),
                         np.repeat(np.arange(50), SEQ_LEN), 50)
out["stats_vs_exact_subset_abs_diff"] = abs(metric.score_from_stats(st)[1] - ex)
print(json.dumps(out, indent=1))
