"""Frozen scorer. The only code that reads SECURE_DIR. Started only through bin/score.

Runs inside envs/infer.sif with: labels (ro), sealed (rw), runs/ (ro), runs/<id> (rw), eval/ (ro;
rw only in --set-noise mode). Never imports candidate code: it reads .npy prediction files only.

Outputs runs/<id>/score.json and merges scorer-owned fields into runs/<id>/record.json.
The vault score goes to SECURE_DIR/sealed/<id>.json and is never printed or written to the repo.
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metric  # noqa: E402

SEQ_LEN, WARMUP = 20_000, 99
TEST_ROWS = 39_400_000
TIME_LIMIT_S = 3600.0
RUNTIME_BUDGET = 0.75          # card: projected test runtime must stay below 75% of the limit
# Platform wall time / local time (L-14 correction: five LB runs give 1.16-1.38; 1.4 is conservative).
# runtime_s is the projected platform runtime (it was local time before 2026-10-28); budget ~49 us/row here.
PLATFORM_FACTOR = 1.4
ZIP_LIMIT_MB = 20.0
RAM_LIMIT_MB = 16 * 1024
PARITY_ATOL = 2e-3             # max |batched - row-by-row| on required rows of the check sample
N_BOOT = 2000
# Per-sequence target units (notes/data_card.md, Targets) and the vault's unit mix as predicted from
# features only (data card, Train-vs-valid shift; no vault labels involved). Diagnostics only (D2).
UNITS = (0.12543, 0.24133, 0.46854, 0.65687)
VAULT_UNIT_MIX = (0.21, 0.19, 0.23, 0.37)

SCORER_FIELDS = ("search_score", "search_t0", "search_t1", "search_se", "gain_norm", "ci_vs_parent",
                 "significant", "noise_std", "runtime_s", "us_per_row", "peak_mem", "artifact_mb",
                 "constraints_ok", "constraint_failures", "parity_max_abs_diff", "preds_sha256",
                 "scored_at", "search_mask", "search_se_seq", "search_vault_mix", "search_by_unit", "search_masked")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_preds(path, n):
    p = np.load(path, mmap_mode="r", allow_pickle=False)
    if p.shape != (n, SEQ_LEN, 2):
        raise ValueError(f"{path}: shape {p.shape}, expected {(n, SEQ_LEN, 2)}")
    if p.dtype != np.float32:
        raise ValueError(f"{path}: dtype {p.dtype}, expected float32")
    if not np.isfinite(p[:, WARMUP:]).all():
        raise ValueError(f"{path}: nonfinite prediction on a required row")
    return p


def flat(y, p, mask2d):
    return y.reshape(-1, 2), p.reshape(-1, 2), mask2d.reshape(-1)


def evaluate(y, p, mask2d):
    yf, pf, mf = flat(y, p, mask2d)
    exact = metric.global_wp(yf, pf, mf)
    seq_index = np.repeat(np.arange(len(y)), SEQ_LEN)
    stats, _ = metric.seq_stats(yf, pf, mf, seq_index, len(y))
    return exact, stats


def search_mask(repo, n):
    """All required rows, unless a frozen reconstructed mask exists (eval/search_mask.npy)."""
    f = repo / "eval" / "search_mask.npy"
    if f.exists():
        m = np.load(f)
        assert m.shape == (n, SEQ_LEN) and not m[:, :WARMUP].any()
        return m, "reconstructed:eval/search_mask.npy"
    m = np.zeros((n, SEQ_LEN), dtype=bool)
    m[:, WARMUP:] = True
    return m, "all_required_rows"


def emulated_search_mask(repo, n):
    """Secondary diagnostic mask (D5): one frozen Bernoulli draw from the feature-only emulator of the official
    is_scored mask (notes/insights.md I-14..I-17). Never the primary search score."""
    v = json.loads((repo / "data/dev/meta.json").read_text())["split_version"]
    f = repo / "eval" / f"search_mask_emulated_v{v}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    assert np.array_equal(z["search_ids"], np.load(repo / "data/dev/search_ids.npy"))
    m = np.unpackbits(z["packed"], axis=1, count=SEQ_LEN).astype(bool)
    assert m.shape == (n, SEQ_LEN) and not m[:, :WARMUP].any()
    return m


def search_chains(repo, n):
    """Chain id per search sequence from the frozen split that data/dev was built from."""
    v = json.loads((repo / "data/dev/meta.json").read_text())["split_version"]
    sp = json.loads((repo / "data/splits" / f"split_v{v}.json").read_text())
    assert np.array_equal(np.array(sp["search_ids"]), np.load(repo / "data/dev/search_ids.npy"))
    chains = np.array(sp["search_chain"]) if "search_chain" in sp else np.arange(n)  # v1: no chains
    assert chains.shape == (n,)
    return chains


def seq_units(y):
    """Unit group index per sequence: the unit whose integer multiples fit the nonzero targets best."""
    units = np.array(UNITS)
    out = np.empty(len(y), dtype=np.int64)
    for s in range(len(y)):
        t = np.asarray(y[s, WARMUP:], dtype=np.float64).ravel()
        t = t[t != 0]
        r = t[None] / units[:, None]
        resid = np.abs(r - np.round(r)).mean(1)
        out[s] = int(resid.argmin())
        # UNITS carry 5 decimals, so large k drift a little; a wrong unit leaves residuals near 0.25.
        assert resid[out[s]] < 0.05, f"search seq {s}: no unit fits (residuals {resid})"
    return out


def unit_diagnostics(stats, units):
    """Search WP per unit group, and pooled WP with sequences reweighted to the vault's predicted unit mix."""
    n = len(units)
    by_unit, f = {}, np.zeros(n)
    for g, u in enumerate(UNITS):
        sel = units == g
        rho, s = metric.score_from_stats(stats[sel]) if sel.any() else ((0.0, 0.0), None)
        by_unit[str(u)] = {"score": s, "t0": float(rho[0]), "t1": float(rho[1]), "n_seq": int(sel.sum())}
        if sel.any():
            f[sel] = VAULT_UNIT_MIX[g] / (sel.sum() / n)
    _, vault_mix = metric.score_from_stats(stats * f[:, None, None])
    return by_unit, vault_mix


def score_run(a):
    repo, secure = Path(a.repo), Path(a.secure)
    run = repo / "runs" / a.run_id
    lab = secure / "labels"
    rec_path = run / "record.json"
    rec = json.loads(rec_path.read_text()) if rec_path.exists() else {"id": a.run_id}

    y_s = np.load(lab / "search_y.npy", mmap_mode="r")
    y_v = np.load(lab / "vault_y.npy", mmap_mode="r")
    m_v = np.load(lab / "vault_mask.npy") & (np.arange(SEQ_LEN) >= WARMUP)[None]
    assert np.array_equal(np.load(lab / "search_ids.npy"), np.load(repo / "data/dev/search_ids.npy"))
    assert np.array_equal(np.load(lab / "vault_ids.npy"), np.load(repo / "data/dev/vault_ids.npy"))

    p_s = load_preds(run / "preds" / "search.npy", len(y_s))
    p_v = load_preds(run / "preds" / "vault.npy", len(y_v))
    m_s, mask_name = search_mask(repo, len(y_s))

    exact, stats = evaluate(y_s, p_s, m_s)
    chains = search_chains(repo, len(y_s))
    _, boot = metric.score_from_stats(stats, metric.group_bootstrap_counts(chains, N_BOOT, seed=0))
    _, boot_seq = metric.score_from_stats(stats, metric.bootstrap_counts(len(y_s), N_BOOT, seed=0))
    by_unit, vault_mix = unit_diagnostics(stats, seq_units(y_s))
    m_emu = emulated_search_mask(repo, len(y_s))
    masked = evaluate(y_s, p_s, m_emu)[0]["score"] if m_emu is not None else None
    noise_f = repo / "eval" / "noise.json"
    noise_std = json.loads(noise_f.read_text())["noise_std"] if noise_f.exists() else None

    out = {"id": a.run_id, "search_score": exact["score"], "search_t0": exact["t0"], "search_t1": exact["t1"],
           "search_rows": exact["rows"], "search_se": float(boot.std(ddof=1)),
           "search_se_seq": float(boot_seq.std(ddof=1)), "search_vault_mix": vault_mix,
           "search_by_unit": by_unit, "search_masked": masked, "search_mask": mask_name,
           "noise_std": noise_std, "scored_at": dt.datetime.now().isoformat(timespec="seconds")}

    # Parent comparisons (paired, identical rows, chain-level bootstrap: chains are correlated).
    cis, gains = {}, {}
    for pid in rec.get("parent_ids") or []:
        pp = repo / "runs" / pid / "preds" / "search.npy"
        ps = repo / "runs" / pid / "score.json"
        if not (pp.exists() and ps.exists()):
            cis[pid] = None
            continue
        par_score = json.loads(ps.read_text())
        if par_score.get("preds_sha256", {}).get("search") not in (None, sha256(pp)):
            raise ValueError(f"parent {pid} search preds changed since it was scored")
        _, stats_p = evaluate(y_s, load_preds(pp, len(y_s)), m_s)
        cis[pid] = metric.paired_bootstrap(stats, stats_p, N_BOOT, seed=0, groups=chains)
        if noise_std:
            gains[pid] = (exact["score"] - par_score["search_score"]) / noise_std
    out["ci_vs_parent"] = cis
    out["gain_norm"] = max(gains.values()) if gains else None
    best_pid = max(gains, key=gains.get) if gains else None
    out["significant"] = bool(best_pid and noise_std and gains[best_pid] > 2.0
                              and cis[best_pid] and cis[best_pid]["lo"] > 0)

    # Constraints from the row-by-row check (bin/score ran eval/run_solution.py in the competition image).
    fails = []
    chk = json.loads((run / "logs" / "check_rowbyrow.json").read_text()) if a.check else None
    chk_preds = run / "logs" / "check_rowbyrow_preds.npy"
    if chk:
        if chk_preds.exists() and chk["rows"]:
            p_chk = np.load(chk_preds)
            stored = (p_s if chk["split"] == "search" else p_v)[chk["rows"]]
            diff = float(np.abs(p_chk[:, WARMUP:] - stored[:, WARMUP:]).max())
        else:
            diff = float("inf")
        out["parity_max_abs_diff"] = diff
        out["us_per_row"] = chk["us_per_row"]
        out["runtime_s"] = PLATFORM_FACTOR * (chk["us_per_row"] * 1e-6 * TEST_ROWS + chk["init_s"])
        out["peak_mem"] = chk["peak_rss_mb"]
        if diff > PARITY_ATOL:
            fails.append(f"parity: batched preds differ from row-by-row by {diff:.2e} > {PARITY_ATOL}")
        if chk["errors"]:
            fails.append(f"interface errors: {chk['errors'][:3]}")
        if not chk.get("deterministic", False):
            fails.append("non-deterministic predictions across runs")
        if out["runtime_s"] > RUNTIME_BUDGET * TIME_LIMIT_S:
            fails.append(f"projected platform runtime {out['runtime_s']:.0f}s > {RUNTIME_BUDGET * TIME_LIMIT_S:.0f}s")
        if chk["peak_rss_mb"] > RAM_LIMIT_MB * 0.75:
            fails.append(f"peak RSS {chk['peak_rss_mb']:.0f} MB > 75% of 16 GB")
    else:
        fails.append("row-by-row check not run")
    zp = run / "submission.zip"
    out["artifact_mb"] = zp.stat().st_size / 2**20 if zp.exists() else None
    if out["artifact_mb"] is None or out["artifact_mb"] > ZIP_LIMIT_MB:
        fails.append(f"submission.zip missing or > {ZIP_LIMIT_MB} MB")
    out["constraint_failures"] = fails
    out["constraints_ok"] = not fails
    out["preds_sha256"] = {"search": sha256(run / "preds" / "search.npy"), "vault": sha256(run / "preds" / "vault.npy")}

    # Vault: sealed, never printed.
    vexact, _ = evaluate(y_v, p_v, m_v)
    sealed = {"id": a.run_id, "vault_score": vexact["score"], "vault_t0": vexact["t0"], "vault_t1": vexact["t1"],
              "vault_rows": vexact["rows"], "preds_sha256": out["preds_sha256"]["vault"], "scored_at": out["scored_at"]}
    (secure / "sealed" / f"{a.run_id}.json").write_text(json.dumps(sealed, indent=1))

    (run / "score.json").write_text(json.dumps(out, indent=1))
    rec.update({k: out.get(k) for k in SCORER_FIELDS})
    rec_path.write_text(json.dumps(rec, indent=1))
    summary = {k: out[k] for k in ("id", "search_score", "search_t0", "search_t1", "search_se", "search_se_seq",
                                   "search_vault_mix", "search_masked", "gain_norm",
                                   "significant", "constraints_ok", "constraint_failures", "runtime_s",
                                   "parity_max_abs_diff", "artifact_mb")}
    summary["ci_vs_parent"] = {k: (v and {kk: round(vv, 6) for kk, vv in v.items() if kk in ("mean", "lo", "hi")})
                               for k, v in cis.items()}
    summary["search_by_unit"] = {u: (d["score"] and round(d["score"], 5), d["n_seq"]) for u, d in by_unit.items()}
    print(json.dumps(summary, indent=1))


def set_noise(a):
    repo = Path(a.repo)
    scores = [json.loads((repo / "runs" / r / "score.json").read_text())["search_score"] for r in a.set_noise]
    out = {"noise_std": float(np.std(scores, ddof=1)), "runs": a.set_noise, "scores": scores,
           "mean": float(np.mean(scores)), "set_at": dt.datetime.now().isoformat(timespec="seconds")}
    (repo / "eval" / "noise.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--secure", required=True)
    ap.add_argument("--run-id")
    ap.add_argument("--check", action="store_true", help="row-by-row check output is present in logs/")
    ap.add_argument("--set-noise", nargs="+", metavar="RUN_ID")
    args = ap.parse_args()
    set_noise(args) if args.set_noise else score_run(args)
