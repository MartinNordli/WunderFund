"""Synthetic checks for the D2 scorer diagnostics (python eval/test_d2.py, infer image, no labels)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metric  # noqa: E402
import run_eval as ev  # noqa: E402

rng = np.random.default_rng(0)
n, L = 40, ev.SEQ_LEN
units = rng.integers(0, 4, n)
k = rng.integers(-6, 4, (n, L, 2))
y = (np.array(ev.UNITS)[units][:, None, None] * k).astype(np.float32)
p = (y + rng.normal(0, 1.0, y.shape) + units[:, None, None] * 0.3).astype(np.float32)
mask = np.zeros((n, L), bool)
mask[:, ev.WARMUP:] = True

assert np.array_equal(ev.seq_units(y), units), "unit identification"
exact, stats = ev.evaluate(y, p, mask)
by_unit, vault_mix = ev.unit_diagnostics(stats, units)
for g, u in enumerate(ev.UNITS):
    sel = units == g
    ref = metric.global_wp(y[sel].reshape(-1, 2), p[sel].reshape(-1, 2), mask[sel].reshape(-1))["score"]
    assert abs(by_unit[str(u)]["score"] - ref) < 1e-9, (u, by_unit[str(u)]["score"], ref)
# reweighting by f is the same as replicating sequences f times (integer f here)
f = np.array([ev.VAULT_UNIT_MIX[g] / ((units == g).sum() / n) for g in units])
_, rw = metric.score_from_stats(stats * f[:, None, None])
assert abs(rw - vault_mix) < 1e-12
rep = np.repeat(np.arange(n), 2)
_, dbl = metric.score_from_stats(stats[rep])
assert abs(dbl - exact["score"]) < 1e-9, "duplicating every sequence leaves the pooled score unchanged"

_, stats_b = ev.evaluate(y, (p + rng.normal(0, 0.5, p.shape)).astype(np.float32), mask)
a = metric.paired_bootstrap(stats, stats_b, 500, seed=1)
b = metric.paired_bootstrap(stats, stats_b, 500, seed=1, groups=np.arange(n))
assert a["mean"] == b["mean"] and a["lo"] == b["lo"], "singleton groups == sequence bootstrap"
c = metric.paired_bootstrap(stats, stats_b, 500, seed=1, groups=np.arange(n) // 5)
assert c["unit"] == "group" and c["sd"] > 0
cnt = metric.group_bootstrap_counts(np.arange(n) // 5, 50, seed=0)
assert (cnt.reshape(50, n // 5, 5) == cnt.reshape(50, n // 5, 5)[..., :1]).all(), "chain members share a multiplicity"
print("D2 checks passed; by_unit", {u: round(d["score"], 4) for u, d in by_unit.items()}, "vault_mix", round(vault_mix, 4),
      "seq sd", round(a["sd"], 5), "chain(5) sd", round(c["sd"], 5))
