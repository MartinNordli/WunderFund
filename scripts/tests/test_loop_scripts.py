"""Dummy-record tests for build_journal.py and select_next.py (stdlib; python3 scripts/tests/test_loop_scripts.py)."""
import json
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_journal  # noqa: E402
import select_next  # noqa: E402


def mk(runs, rid, t, **kw):
    d = runs / rid
    d.mkdir(parents=True)
    rec = {"id": rid, "created_at": t, "search_score": None, "split_version": build_journal.CURRENT_SPLIT, **kw}
    (d / "record.json").write_text(json.dumps(rec))


def decide(runs, seed):
    recs, isv = select_next.load(runs)
    return select_next.decide(recs, isv, random.Random(seed))


def ok(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    assert cond, msg


with tempfile.TemporaryDirectory() as tmp:
    runs = Path(tmp)
    v = dict(constraints_ok=True, reviewer_verdict="accept")
    mk(runs, "old-split", 1000, strategy_arm="baseline", search_score=0.99, model_family="gru", core_techniques=["gru"],
       constraints_ok=True, reviewer_verdict="accept", split_version=build_journal.CURRENT_SPLIT - 1)
    ok(not build_journal.is_valid(json.loads((runs / "old-split" / "record.json").read_text())),
       "record from an older split is invalid")
    # 1. only baselines: every arm untried; ensemble locked (1 family)
    for s in range(3):
        mk(runs, f"base-s{s}", s, strategy_arm="baseline", search_score=0.60 + s * 1e-3, model_family="gru",
           core_techniques=["gru"], **v)
    ds = [decide(runs, k) for k in range(300)]
    ok(all(not d["ensemble_allowed"] for d in ds), "ensemble locked with < 3 families")
    ok(all(d["arm"] != "ensemble" for d in ds), "ensemble never chosen while locked")
    ok(all(d["parent_ids"] and d["parent_ids"][0].startswith("base") for d in ds), "parents drawn from valid nodes")
    top = Counter(d["parent_ids"][0] for d in ds)
    ok(top["base-s2"] > top["base-s0"], f"rank sampling favours best parent {dict(top)}")
    # 2. three families, mixed outcomes
    t = 10
    for i, (arm, fam, g, okc, verdict) in enumerate([
            ("conservative", "gru", 2.5, True, "accept"), ("conservative", "gru", 0.5, True, "accept"),
            ("aggressive_rewrite", "transformer", -1.0, True, "accept"), ("contrarian", "gbdt", 0.1, True, "accept"),
            ("tuned_specialist", "gru", 1.0, False, None), ("robust_simple", "linear", 0.0, True, "reject")]):
        mk(runs, f"e{i}", t + i, strategy_arm=arm, search_score=0.61 + g * 1e-3, gain_norm=g, model_family=fam,
           core_techniques=[fam], constraints_ok=okc, reviewer_verdict=verdict, significant=g > 2)
    ds = [decide(runs, k) for k in range(2000)]
    ok(all(d["ensemble_allowed"] for d in ds), "ensemble unlocked with >= 3 valid families")
    arms = Counter(d["arm"] for d in ds)
    ok(arms["ensemble"] > 0, f"untried ensemble gets explored {dict(arms)}")
    tbl = ds[0]["arms"]
    ok(tbl["tuned_specialist"]["mean_gain_norm"] == -1.0, "constraint failure -> FAIL_REWARD")
    ok(tbl["robust_simple"]["mean_gain_norm"] == -1.0, "reviewer reject -> FAIL_REWARD")
    xo = [d for d in ds if d["operator"] == "crossover"]
    non_ens = [d for d in ds if d["arm"] != "ensemble"]
    rate = len(xo) / len(non_ens)
    ok(0.10 < rate < 0.20, f"crossover rate among non-ensemble dispatches {rate:.3f} ~ 0.15")
    ok(all(len(set(d["parent_ids"])) == 2 for d in xo), "crossover has two distinct parents")
    # 3. budget: 9 exploit dispatches in a row -> must force explore
    for i in range(9):
        mk(runs, f"x{i}", 100 + i, strategy_arm="conservative", search_score=0.61, gain_norm=0.1, model_family="gru",
           core_techniques=["gru"], **v)
    ds = [decide(runs, k) for k in range(300)]
    ok(all(d["arm"] in select_next.EXPLORE for d in ds), "budget forces explore after exploit streak")
    ok(ds[0]["flags"]["plateau"], f"plateau flagged ({ds[0]['flags']['experiments_since_significant_gain']} since gain)")
    # 4. surprise flag: |score - parent| = |gain_norm| * noise_std against SURPRISE_ABS
    mk(runs, "zmid", 200, strategy_arm="conservative", search_score=0.7, gain_norm=-4.0, noise_std=0.001,
       model_family="gru", core_techniques=["gru"], **v)
    ok(not decide(runs, 0)["flags"]["surprise"], "no surprise for a 0.004 move")
    mk(runs, "zbig", 201, strategy_arm="conservative", search_score=0.7, gain_norm=-12.0, noise_std=0.001,
       model_family="gru", core_techniques=["gru"], **v)
    ok(decide(runs, 0)["flags"]["surprise"], "surprise flagged for a 0.012 move")
    mk(runs, "zxo", 202, strategy_arm="conservative", search_score=0.7, gain_norm=18.0, noise_std=0.001,
       ci_vs_parent={"pa": {"mean": 0.018}, "pb": {"mean": 0.007}}, model_family="gru", core_techniques=["gru"], **v)
    ok(not decide(runs, 0)["flags"]["surprise"], "crossover: move measured vs the strongest parent")
    # 5. journal
    recs = build_journal.load_records(runs)
    ok([r["id"] for r in recs][:3] == ["base-s0", "base-s1", "base-s2"], "journal sorted by creation")
print("all tests passed")
