"""gm-4: covariate-shift importance weights for TRAINING sequences (features only, no labels).

An adversarial classifier (LightGBM) separates train_X from vault_X sequences using per-sequence
feature summaries. Each training sequence gets a cross-fitted (out-of-fold) probability p of being a
vault sequence; its weight is the tempered, prior-corrected density ratio

    w = clip(((p / (1 - p)) * (n_train / n_vault)) ** tau, lo, hi),  then renormalised to mean 1

over the sequences actually trained on. Only features are used: vault/search labels are sealed.
The weights only change the training loss; nothing here is used at inference.

  python -m src.shift_weights --out runs/<id>/shift [--taus 0.25 0.5]
writes summ_train.npy / summ_vault.npy (cache), p_oof.npz, weights_tau<t>.npy (train_ids order) and
shift.json (AUC, weight quantiles, ESS per tau).
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .data import load_split


def seq_summary(x):
    """x (T, 112) float32 -> per-column [mean, std, mean |diff|, frac(diff != 0)] (448,)."""
    x = np.asarray(x, dtype=np.float32)
    d = np.diff(x, axis=0)
    return np.concatenate([x.mean(0), x.std(0), np.abs(d).mean(0), (d != 0).mean(0)]).astype(np.float32)


def summaries(X, cache, workers=8, log=print):
    cache = Path(cache)
    if cache.is_file():
        return np.load(cache)
    t0 = time.time()
    n = len(X)
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(lambda i: seq_summary(X[i]), range(n)))
    S = np.stack(out)
    np.save(cache, S)
    log(f"summaries {cache.name} {S.shape} in {time.time() - t0:.0f}s")
    return S


def adversarial_oof(S_tr, S_va, folds_tr, k=5, seed=0, log=print):
    """Cross-fitted P(vault | summary). Train seqs keep their chain-grouped OOF folds; vault seqs get
    random folds. Returns (p_tr, p_va, auc, per-fold aucs)."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    folds_va = rng.integers(0, k, len(S_va))
    S = np.concatenate([S_tr, S_va])
    lab = np.concatenate([np.zeros(len(S_tr)), np.ones(len(S_va))])
    fold = np.concatenate([folds_tr, folds_va])
    p = np.zeros(len(S))
    params = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_child_samples=40,
                  feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  n_estimators=300, deterministic=True, force_row_wise=True, num_threads=8,
                  seed=seed, verbose=-1)
    aucs = []
    for f in range(k):
        te = fold == f
        clf = lgb.LGBMClassifier(**params)
        clf.fit(S[~te], lab[~te])
        p[te] = clf.predict_proba(S[te])[:, 1]
        aucs.append(float(roc_auc_score(lab[te], p[te])))
        log(f"adv fold {f}: auc {aucs[-1]:.4f}")
    auc = float(roc_auc_score(lab, p))
    return p[: len(S_tr)], p[len(S_tr):], auc, aucs


def make_weights(p_tr, n_tr, n_va, tau, lo=0.2, hi=10.0, norm_idx=None, eps=1e-6):
    """Tempered prior-corrected density ratio, clipped, renormalised to mean 1 over norm_idx."""
    p = np.clip(p_tr, eps, 1 - eps)
    r = (p / (1 - p)) * (n_tr / n_va)
    w = np.clip(r ** tau, lo, hi)
    ref = w if norm_idx is None else w[norm_idx]
    return (w / ref.mean()).astype(np.float32)


def ess(w):
    w = np.asarray(w, dtype=np.float64)
    return float(w.sum() ** 2 / (w * w).sum())


def describe(w):
    q = np.quantile(w, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    return {"quantiles_0_1_5_25_50_75_95_99_100": [round(float(v), 4) for v in q],
            "ess": round(ess(w), 1), "n": int(len(w)), "ess_frac": round(ess(w) / len(w), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.25, 0.5])
    ap.add_argument("--val_seqs", type=int, default=256)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = load_split("train"), load_split("vault")
    S_tr = summaries(tr["X"], out / "summ_train.npy")
    S_va = summaries(va["X"], out / "summ_vault.npy")
    p_tr, p_va, auc, aucs = adversarial_oof(S_tr, S_va, tr["folds"])
    np.savez(out / "p_oof.npz", p_train=p_tr, p_vault=p_va)
    # the sequences actually trained on = train minus the internal val (src.main.split_indices)
    idx = np.arange(len(tr["folds"]))
    val = idx[tr["folds"] == 0][: a.val_seqs]
    fit_idx = np.setdiff1d(idx, val)
    rep = {"auc_oof": round(auc, 4), "auc_folds": [round(x, 4) for x in aucs],
           "n_train": int(len(S_tr)), "n_vault": int(len(S_va)), "n_fit": int(len(fit_idx)),
           "p_train_quantiles_1_5_25_50_75_95_99": [round(float(v), 5) for v in
                                                   np.quantile(p_tr, [.01, .05, .25, .5, .75, .95, .99])],
           "frac_clip_lo": {}, "frac_clip_hi": {}, "weights": {}}
    for tau in a.taus:
        w = make_weights(p_tr, len(S_tr), len(S_va), tau, norm_idx=fit_idx)
        np.save(out / f"weights_tau{tau:g}.npy", w)
        raw = np.clip((np.clip(p_tr, 1e-6, 1 - 1e-6) / (1 - np.clip(p_tr, 1e-6, 1 - 1e-6))
                       * (len(S_tr) / len(S_va))) ** tau, 0, None)
        rep["frac_clip_lo"][f"{tau:g}"] = round(float((raw[fit_idx] <= 0.2).mean()), 4)
        rep["frac_clip_hi"][f"{tau:g}"] = round(float((raw[fit_idx] >= 10).mean()), 4)
        rep["weights"][f"{tau:g}"] = {"fit": describe(w[fit_idx]), "val": describe(w[val])}
    (out / "shift.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
