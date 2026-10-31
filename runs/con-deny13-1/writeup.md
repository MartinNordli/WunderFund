# con-deny13-1: per-sequence episodic cache keyed by exact book state (idea deny-13). STATUS: FAILED at the stage-0 gate

Arm: contrarian. Operator: mutation. Base: cons-level-1 (ae2e444, its checkpoint and stored preds). CPU only, no GPU used.
Branch exp/con-deny13-1. Stage 1 (readout fit, preds/, submission/) was not run, because the gate failed on (b) and (c).

## What was built
- `src/epcache.py` (vectorized, for analysis) and `src/solution_epcache.py` (`CacheRow`, the row-by-row numpy/dict
  reference meant for inference). `tests/test_epcache.py` checks that the two agree (max abs diff < 1e-6 on 3000 rows of
  a train seq), that the cache is causal (changing rows >= 1500 leaves rows < 1500 bit-identical), and that state resets
  on a new sequence. The test passed (run directly, since the image has no pytest).
- Outcomes are observable only. The decoder is a fixed linear decoder (ridge OLS) that maps the 52 i0 code differences
  z_s - z_{s-1} to clip(dk1 - dk0, -4, 4)/2. It was fit once on i0 price-change rows of 300 fold-1..4 train seqs
  (1.21M events). Its sign accuracy is 0.949 on the fit set and 0.979 on 50 held-out val seqs, and its corr with the
  move class is 0.66 / 0.69. The same weights decode i1 transitions. For a row r, the outcomes at H in {50, 150, 500}
  are the decoded i0 net move, the decoded i1 net move, and the i0 price-change count over (r, r+H]. They enter the
  accumulator of row r's key at step r+H.
- Fine key = exact i0 p0-21 + i0 dp0-3 (as float32 bytes). Coarse key = i0 dp0-3. There are 11 features per key
  level: log1p(matured count at H=50), 9 shrunk means (sum + 3 g)/(n + 3), where g is the sequence's global matured
  mean and serves as the count-0 fallback, and log1p(steps since the key's previous visit). That is 22 features in
  total.
- `scripts/deny13_stage0.py` runs the gate. The cons-level-1 val preds came from a CPU predict of its checkpoint on
  the 256 internal-val seqs (first 256 fold-0 train seqs, 34 s). They reproduce its logged val_wp of 0.43810 exactly.
  Output: `runs/con-deny13-1/logs/stage0.json`.

## Stage-0 results (256 internal-val train seqs, all required rows s >= 99, train labels only)
| check | value | gate | verdict |
|---|---|---|---|
| (a) share of rows whose fine key has >= 5 matured visits (H=50) | **0.942** (coarse 0.974, median fine count 2204) | >= 0.30 | pass |
| (b) max abs partial corr of an outcome-mean feature with t0/t1 after regressing out [1, p0, p1], abs(y)-weighted | **0.0169** (coarse_m0_H50 on t1) | >= 0.03 | **fail** |
| (b') same, unweighted | 0.044 (driven by the nev event-count features, i.e. activity / abs(y) magnitude, which the abs(y)-weighted metric does not reward) | | |
| (b'') cross-fitted multivariate partial corr (weighted) of the fitted add-on, per target | all features 0.003 / 0.005; m0/m1 means only 0.010 / 0.004 | | |
| (c) cross-fitted 2-fold WLS readout [1, p0, p1, 22 feats] vs GRU alone, all-rows WP | 0.43585 vs 0.43810 = **-0.0023** (halves -0.0017 / -0.0012); vs the GRU-only recalibration [1, p0, p1] (0.43689): -0.0010 | >= +0.002 | **fail** |
| (c') residual-fit add-on p + s * F c (GRU coef fixed at 1), cross-fitted | all feats: s=0.5 -0.0002, s=1 -0.0011; outcome means: -0.0003 / -0.0011; m0/m1 means: +0.00001 / -0.0003 | | |

The sequence-bootstrap SE of the (c) gain is 0.0008 (1000 resamples of the 256 seqs), so -0.0023 is about 2.9 SE
below zero. The add-on hurts. It does not just fail to help.

The partial correlations follow a consistent pattern. The decoded-move means at a key load positively on t0 and
negatively on t1, about +0.011 to +0.015 and -0.013 to -0.017. That is the d = (t0 - t1)/2 direction (I-8). The cache
does carry a little d-information that the GRU leaves out, but it is about 0.015 in partial-corr terms. A
cross-fitted linear readout cannot extract a positive WP gain from it.

## Runtime
- Gate compute: about 2 min per stage-0 run on CPU (feature building 0.1 s/seq vectorized).
- Row-by-row `CacheRow` reference (unoptimised, numpy small-array ops plus dict), infer image, 1 thread, 2 vault
  seqs: **72.6 us/row on this shared Xeon 6248R** (about 2x slower than the 8470, so roughly 35 us/row
  8470-equivalent). That is far above the <= 7 us/row target. A pure-Python-scalar rewrite would be needed even if the
  signal had been there.

## Surprises / notes
- Revisits are almost universal. 94% of rows have >= 5 matured visits of their exact key, and the median count is
  2204, because the book state persists over many consecutive rows. So the "capacity gap" premise is not what limits
  this idea. Recurring keys do not carry outcome information about t that the GRU lacks (consistent with L-12: the
  target needs the unobservable future-price term, and past observable outcomes at the same book state do not predict
  it).
- Even the GRU-only [1, p0, p1] abs(y)-WLS recalibration loses 0.0012 cross-fitted. WLS is not WP-optimal and adds
  fitting noise. The residual-fit variant (c') avoids that, and it is still <= 0.
