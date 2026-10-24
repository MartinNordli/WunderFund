"""Feature-only event shares on required rows (steps 99-19999), train vs search vs vault.

The vault mask selects 3,528,273 of 37,274,573 required rows (9.47%, frozen-code count; the mask itself is
sealed and NOT read here). A feature-defined event whose vault share is close to 9.47% is a candidate
hypothesis for what is_scored selects; this script only reports shares. 500 sequences per split.
Outputs $WF_RUN_DIR/event_shares.json.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

D = os.environ.get("WF_DATA", "data/dev")
OUT = os.environ.get("WF_RUN_DIR", "runs/anomaly")
t_ = time.time()
SPL = {"train": 9546, "search": 1061, "vault": 1873}
rng = np.random.default_rng(15)
GROUPS = {"i0_bid_p": (0, 11), "i0_ask_p": (11, 22), "i0_p": (0, 22), "i0_v": (22, 44), "i0_dp": (44, 48), "i0_dv": (48, 52),
          "i1_p": (52, 74), "i1_v": (74, 96), "i1_dp": (96, 100), "i1_dv": (100, 104)}
NAMES = None


def one(args):
    split, i = args
    x = np.asarray(np.load(f"{D}/{split}_X.npy", mmap_mode="r")[i])
    ch = {g: np.r_[False, np.any(x[1:, a:b] != x[:-1, a:b], 1)][99:] for g, (a, b) in GROUPS.items()}
    for j in range(104, 112):
        ch[f"a{j - 104}"] = np.r_[False, x[1:, j] != x[:-1, j]][99:]
    ev = dict(ch)
    ev["i0_p_and_i0_dp"] = ch["i0_p"] & ch["i0_dp"]
    ev["i0_dp_not_p"] = ch["i0_dp"] & ~ch["i0_p"]
    ev["i0_dv_not_p"] = ch["i0_dv"] & ~ch["i0_p"]
    ev["i0_p_or_i1_p"] = ch["i0_p"] | ch["i1_p"]
    ev["i0_p_and_i1_p"] = ch["i0_p"] & ch["i1_p"]
    ev["i0_bid_not_ask"] = ch["i0_bid_p"] & ~ch["i0_ask_p"]
    ev["i0_ask_not_bid"] = ch["i0_ask_p"] & ~ch["i0_bid_p"]
    ev["i0_p_not_dp"] = ch["i0_p"] & ~ch["i0_dp"]
    ev["i0_eq_i1_prices"] = np.all(x[99:, 0:22] == x[99:, 52:74], 1)
    ev["a7_sentinel"] = np.abs(x[99:, 111] + 5.1993) < 1e-3
    ev["a7_leaves_sentinel"] = (~ev["a7_sentinel"]) & np.r_[np.abs(x[98:-1, 111] + 5.1993) < 1e-3]
    ev["a5_sentinel"] = np.abs(x[99:, 109] + 5.1993) < 1e-3
    ev["i0_dv0_sentinel"] = np.abs(x[99:, 48] + 5.1993) < 1e-3
    ev["no_feature_change_at_all"] = ~np.r_[False, np.any(x[1:] != x[:-1], 1)][99:]
    pc = np.cumsum(np.r_[False, np.any(x[1:, 0:22] != x[:-1, 0:22], 1)])
    ev["first_i0_p_change_after_>=10_quiet_steps"] = ch["i0_p"] & ((pc[99:] - pc[89:-10]) == 1)
    return {k: float(v.mean()) for k, v in ev.items()}


if __name__ == "__main__":
    jobs = [(s, int(i)) for s, n in SPL.items() for i in np.sort(rng.choice(n, 500, replace=False))]
    with Pool(4) as p:
        outs = p.map(one, jobs, chunksize=8)
    res = {"vault_scored_share": 3528273 / 37274573}
    for s in SPL:
        o = [r for (sp, _), r in zip(jobs, outs) if sp == s]
        res[s] = {k: round(float(np.mean([r[k] for r in o])), 4) for k in o[0]}
    keys = list(res["vault"].keys())
    res["closest_to_vault_share"] = sorted(keys, key=lambda k: abs(res["vault"][k] - res["vault_scored_share"]))[:6]
    json.dump(res, open(f"{OUT}/event_shares.json", "w"), indent=1)
    print(json.dumps(res, indent=1)); print("elapsed", time.time() - t_)
