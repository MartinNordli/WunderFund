"""hft-2 probe, part 2: why decoded momentum ~ uncorrelated with d while per-event sign accuracy is 99.5%.

Uses the decoder saved by hft2_probe.py. For held-out fold-0 sequences:
 - event-level corr(decoded move, oracle move), row-level corr(dec_mom_n, orc_mom_n);
 - d decomposition: orc_mom_n(t) = -(D(t) - D(t at event e-n)) exactly, D = k1-k0 ... check;
 - legal question: corr of decoded momentum with the *future change* of d and with d's innovation relative
   to its lagged value (what the GRU must forecast); and corr with d of lagged-d-free residual.
Output: $WF_RUN_DIR/logs/probe_decoder2.json
"""
import json
import os

import numpy as np
import torch

from src.data import load_split
from src.hft2 import Decoder, I0_COLS, decoder_inputs, event_mask, move_labels

OUT = os.environ.get("WF_RUN_DIR", "runs/agg-hft2-1")
tr = load_split("train")
X, Y, folds = tr["X"], tr["y"], tr["folds"]
rng = np.random.default_rng(0)
f0 = np.where(folds == 0)[0]
_ = rng.choice(np.where(folds != 0)[0], 500, replace=False)
ev_idx = np.sort(rng.choice(f0[:256], 200, replace=False))[:80]
dec = Decoder()
dec.load_state_dict(torch.load(f"{OUT}/logs/probe_decoder.pt"))
dec.eval()
acc = {k: [[], []] for k in ("ev_move", "mom4", "mom16", "dec4_vs_d", "dec4_vs_dfut50", "dec16_vs_dfut50",
                              "dec4_vs_d_minus_dlag", "orc4_vs_dfut50", "dec_level_vs_d")}
for s in ev_idx:
    x = np.asarray(X[s], np.float32)
    y = np.asarray(Y[s], np.float64)
    u = np.abs(y[y != 0]).min()
    k = np.round(y / u)
    ev = event_mask(x, I0_COLS)
    dk0, dk1 = move_labels(y)
    with torch.no_grad():
        md = np.zeros(len(x))
        md[1:][ev[1:]] = dec.expected(torch.from_numpy(decoder_inputs(x[1:][ev[1:]], x[:-1][ev[1:]], I0_COLS)))[0].numpy() / 2
    mo = np.zeros(len(x)); mo[1:][ev[1:]] = (dk1 - dk0)[ev[1:]] / 2
    acc["ev_move"][0].append(md[ev]); acc["ev_move"][1].append(mo[ev])
    e = np.cumsum(ev)
    d = (k[:, 0] - k[:, 1]) / 2
    moms = {}
    for nm, mv in (("dec", md), ("orc", mo)):
        cp = np.r_[0.0, np.cumsum(mv)[ev]]
        for n in (4, 16):
            moms[nm, n] = cp[e] - cp[np.maximum(e - n, 0)]
        moms[nm, "lvl"] = np.cumsum(mv)
    sl = slice(99, len(x) - 50)
    dm = lambda a: a - a.mean()  # noqa
    for key, a, b in (("mom4", moms["dec", 4], moms["orc", 4]), ("mom16", moms["dec", 16], moms["orc", 16]),
                      ("dec4_vs_d", moms["dec", 4], d), ("dec4_vs_dfut50", moms["dec", 4], np.r_[d[50:], d[-50:]] - d),
                      ("dec16_vs_dfut50", moms["dec", 16], np.r_[d[50:], d[-50:]] - d),
                      ("orc4_vs_dfut50", moms["orc", 4], np.r_[d[50:], d[-50:]] - d),
                      ("dec4_vs_d_minus_dlag", moms["dec", 4], d - np.r_[np.zeros(1), d[:-1]]),
                      ("dec_level_vs_d", moms["dec", "lvl"], d)):
        acc[key][0].append(dm(a[sl])); acc[key][1].append(dm(b[sl]))
res = {k: float(np.corrcoef(np.concatenate(v[0]), np.concatenate(v[1]))[0, 1]) for k, v in acc.items()}
# where is the move information? oracle move vs change of d at that row
print(json.dumps(res, indent=1))
json.dump(res, open(f"{OUT}/logs/probe_decoder2.json", "w"), indent=1)
