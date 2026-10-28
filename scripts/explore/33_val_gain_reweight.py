"""Would a label-free vault-likeness reweighting have predicted the weak LB transfer of the innovation gain?

Paired WP gains on the 256 internal-val train sequences (TRAIN labels only; predictions from 32_val_preds.py), under
row reweightings that make train rows look like vault / masked-vault rows. All weights come from features
(or from the D4 mask emulator g fitted earlier on vault features + mask; analysis only):
  all, unit-mix(vault), unit x activity(vault), g_A soft, g_A x scored-unit-mix, g_B soft,
  density ratio r = p/(1-p) of the row-level train-vs-vault classifier (31_innov_shift_report.py, innov_adv.txt),
  r x g_A, r^0.5, subsets by number of clipped innovations and by activity.
Contrasts: innovation gain on wmse trunk (3 seeds), on mse trunk, epochs-6 variant; wmse gain (3 seeds).
LB reference: wmse (baseline-gru-s0 -> cons-gm1-1) transferred ~1.0x, innovations (cons-gm1-1 -> xo) ~0.2x.
Sequence bootstrap (2000). Writes $WF_RUN_DIR/val_gain_reweight.json.
"""
import json, os
from multiprocessing import Pool
import numpy as np
import lightgbm as lgb

REPO = os.environ.get("WF_REPO", ".")
D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
K = json.load(open(f"{REPO}/runs/xo-gm1-sig4-1/submission/input_constants.json"))
PHI = np.asarray(K["phi"], np.float32); C = np.asarray(K["c"], np.float32)
INV = np.asarray(K["inv_sigma"], np.float32); EC = np.float32(K["e_clip"])
GROUPS = [tuple(g) for g in K["event_groups"]]
MODELS = ["baseline-gru-v2-s0", "baseline-gru-v2-s1", "baseline-gru-v2-s2",
          "rev-gm1-s0", "rev-gm1-s1", "cons-gm1-1",
          "rev-xo-s0", "rev-xo-s1", "xo-gm1-sig4-1",
          "cons-sig4-1", "cons-ep6-1", "cons-ep6-2"]
MI = {m: j for j, m in enumerate(MODELS)}
UL = np.array([0.12543, 0.24133, 0.46854, 0.65687])
ACT_E = np.array([0, 50, 100, 200, 400])
W0, L = 99, 19901
folds = np.load(f"{D}/train_folds.npy")
VAL = np.where(folds == 0)[0][:256]
r4 = lambda v: float(np.round(v, 4))


def rowfeat(i):
    X = np.load(f"{D}/train_X.npy", mmap_mode="r")
    x = np.array(X[i], dtype=np.float32)
    prev = np.vstack([np.zeros((1, 112), np.float32), x[:-1]])
    e = np.clip((x - PHI * prev - C) * INV, -EC, EC); e[0] = 0
    bits = np.stack([np.any(x[:, a:b] != prev[:, a:b], 1) for a, b in GROUPS], 1).astype(np.float32); bits[0] = 0
    cs = np.cumsum(bits[:, 0]); act = (cs - np.concatenate([np.zeros(1000), cs[:-1000]])).astype(np.float32)
    F = np.hstack([x, e, bits, act[:, None]])[W0:]
    ncl = (np.abs(e[W0:]) >= EC).sum(1)
    bst = lgb.Booster(model_file=f"{OUT}/innov_adv.txt")
    p = bst.predict(F, num_threads=1)
    return p.astype(np.float32), ncl.astype(np.int16), act[W0:].astype(np.int16)


if __name__ == "__main__":
    with Pool(4) as pool:
        parts = pool.map(rowfeat, list(VAL), chunksize=4)
    padv = np.stack([p[0] for p in parts]); ncl = np.stack([p[1] for p in parts]); act = np.stack([p[2] for p in parts])
    Ytr = np.load(f"{D}/train_y.npy", mmap_mode="r")
    Y = np.stack([np.asarray(Ytr[i, W0:], dtype=np.float64) for i in VAL])  # 256, L, 2
    P = np.load(f"{OUT}/val_preds_12.npy", mmap_mode="r")
    G = np.load(f"{OUT}/mask_g_trainval.npy").reshape(256, L, 2).astype(np.float64)
    grp = np.array([int(np.abs(np.abs(y[y[:, 0] != 0, 0]).min() - UL).argmin()) for y in Y])
    # vault reference distributions (features only)
    Z = np.load(f"{OUT}/innov_shift_acc.npz")
    gva = np.load(f"{OUT}/vault_pred_group.npy")
    vah = Z["vault_act_hist"].astype(np.float64)  # [1873, 5]
    J_v = np.stack([vah[gva == g].sum(0) for g in range(4)]); J_v /= J_v.sum()
    ab = np.searchsorted(ACT_E, act, side="right") - 1
    J_t = np.zeros((4, 5))
    for g in range(4):
        J_t[g] = np.bincount(ab[grp == g].ravel(), minlength=5)
    J_t /= J_t.sum()
    U_v = J_v.sum(1); U_t = J_t.sum(1)
    ev = json.load(open(f"{OUT}/mask_events.json"))
    U_vs = np.array([ev["by_pred_unit"][str(u)]["row_share_of_scored"] for u in UL])
    pc = np.clip(padv.astype(np.float64), 0.02, 0.98); dr = pc / (1 - pc)
    one = np.ones((256, L))
    W = {"all": one,
         "unit_mix_vault": one * (U_v / U_t)[grp][:, None],
         "unit_x_act_vault": (J_v / np.maximum(J_t, 1e-12))[grp[:, None], ab],
         "gA_soft": G[..., 0],
         "gA_x_scored_unit_mix": G[..., 0] * (U_vs / U_t)[grp][:, None],
         "gB_soft": G[..., 1],
         "dens_ratio": dr, "dens_ratio_sqrt": np.sqrt(dr), "dens_ratio_x_gA": dr * G[..., 0],
         "nclip_0": (ncl == 0).astype(float), "nclip_ge1": (ncl >= 1).astype(float),
         "act_ge200": (act >= 200).astype(float), "act_lt50": (act < 50).astype(float)}
    names = list(W)
    # per-seq sufficient statistics: [seq, scheme, k, (Sw, Swy, Swyy, Swp_m.., Swpp_m.., Swyp_m..)]
    M = len(MODELS)
    ST = np.zeros((256, len(names), 2, 3 + 3 * M))
    for s in range(256):
        Pm = np.asarray(P[:, s, W0:], dtype=np.float64).clip(-2, 2)  # M, L, 2
        for k in range(2):
            y = Y[s, :, k].clip(-2, 2); ay = np.abs(y)
            p = Pm[:, :, k]
            for j, nm in enumerate(names):
                w = W[nm][s] * ay
                ST[s, j, k, :3] = [w.sum(), (w * y).sum(), (w * y * y).sum()]
                ST[s, j, k, 3:3 + M] = p @ w
                ST[s, j, k, 3 + M:3 + 2 * M] = (p * p) @ w
                ST[s, j, k, 3 + 2 * M:] = p @ (w * y)

    def wp(S):  # S [..., 3+3M] -> [..., M]
        Sw, Swy, Swyy = S[..., 0:1], S[..., 1:2], S[..., 2:3]
        Sp, Spp, Syp = S[..., 3:3 + M], S[..., 3 + M:3 + 2 * M], S[..., 3 + 2 * M:]
        cyp = Syp / Sw - (Swy / Sw) * (Sp / Sw)
        vy = Swyy / Sw - (Swy / Sw) ** 2; vp = Spp / Sw - (Sp / Sw) ** 2
        return cyp / np.sqrt(vy * vp)

    CON = {"inn_s2": ("xo-gm1-sig4-1", "cons-gm1-1"), "inn_s0": ("rev-xo-s0", "rev-gm1-s0"), "inn_s1": ("rev-xo-s1", "rev-gm1-s1"),
           "inn_mse_s2": ("cons-sig4-1", "baseline-gru-v2-s2"), "inn_ep6_s2": ("cons-ep6-1", "cons-gm1-1"),
           "wmse_s2": ("cons-gm1-1", "baseline-gru-v2-s2"), "wmse_s0": ("rev-gm1-s0", "baseline-gru-v2-s0"),
           "wmse_s1": ("rev-gm1-s1", "baseline-gru-v2-s1")}
    MEANS = {"inn_wmse_mean3": ["inn_s2", "inn_s0", "inn_s1"], "wmse_mean3": ["wmse_s2", "wmse_s0", "wmse_s1"]}
    rng = np.random.default_rng(33)
    cnt = rng.multinomial(256, np.ones(256) / 256, size=2000).astype(np.float64)  # B, 256
    res = {"n_seq": 256, "unit_counts_val": np.bincount(grp, minlength=4).tolist(),
           "vault_unit_mix": [r4(v) for v in U_v], "val_unit_mix": [r4(v) for v in U_t], "schemes": {}}
    for j, nm in enumerate(names):
        w = W[nm]; ess = w.sum() ** 2 / (w ** 2).sum() / w.size
        full = wp(ST[:, j].sum(0)).mean(0)  # M (mean over k)
        boot = wp(np.einsum("bs,skf->bkf", cnt, ST[:, j])).mean(1)  # B, M
        o = {"row_ess_frac": r4(ess), "wp": {m: r4(full[MI[m]]) for m in MODELS}, "gain": {}}
        dl = {}
        for c, (a, b) in CON.items():
            d = full[MI[a]] - full[MI[b]]; db = boot[:, MI[a]] - boot[:, MI[b]]
            dl[c] = (d, db)
            o["gain"][c] = [r4(d), r4(db.std())]
        for c, lst in MEANS.items():
            d = np.mean([dl[x][0] for x in lst]); db = np.mean([dl[x][1] for x in lst], 0)
            dl[c] = (d, db)
            o["gain"][c] = [r4(d), r4(db.std())]
        res["schemes"][nm] = o
    base = res["schemes"]["all"]["gain"]
    res["transfer_ratio_vs_all"] = {nm: {c: r4(res["schemes"][nm]["gain"][c][0] / base[c][0]) for c in ("inn_wmse_mean3", "inn_s2", "inn_mse_s2", "wmse_mean3", "wmse_s2")}
                                    for nm in names}
    # LB-noise proxy: paired SE of the masked-like (gA soft) innovation difference, scaled to test-sized sets
    se256 = res["schemes"]["gA_soft"]["gain"]["inn_s2"][1]
    res["paired_se_gA_inn_s2_scaled"] = {f"n_seq_{n}": r4(se256 * np.sqrt(256 / n)) for n in (493, 985, 1970)}
    res["note"] = "sequence-bootstrap SEs; the scorer's chain SE is ~2.2x larger (CLAUDE.md D2)"
    json.dump(res, open(f"{OUT}/val_gain_reweight.json", "w"), indent=1)
    for nm in names:
        print(nm, res["schemes"][nm]["row_ess_frac"], json.dumps(res["schemes"][nm]["gain"]), flush=True)
    print(json.dumps(res["transfer_ratio_vs_all"]))
    print(json.dumps(res["paired_se_gA_inn_s2_scaled"]))
