# Speed probes 2026-10-31 (idun-07-06, Xeon Gold 6248R, cpu 31 pinned; ~2.0x slower than the 8470 for ORT)

jaxprobe.py (K members of a 2x128 GRU packed into ONE jitted JAX step; jax 0.10.2 is in infer.sif because the
official Dockerfile installs orbax-checkpoint):
  jax K=1/2/3/5: 95.0 / 143.0 / 184.4 / 264.4 us/row
  ort K=1/2/3 (runs/speed-1/menu lean cores): 41.9 / 115.4 / 168.1 us/row (8470: 20.8 / 56.6 / 120.7 -> ratio ~2.0-2.04 for K<=2)
  -> JAX is dead: ~50 us dispatch overhead per call, worse than ORT at every K.

runs/speed-1/menu2.py time (same node):
  lstm_h128 fp32 67.5, lstm_h128_q8 31.0, lstm_h192_q8 38.5, lstm_h256_q8 63.9 (8470: 43.5 -> ratio 1.47),
  lowrank_h160_r64 54.4, bidi2_h96 88.1, bidi2_h128 131.9.
  -> an int8 2x128 LSTM member costs ~0.74x a fp32 2x128 GRU core. Three int8 members + front-end would be
     ~50-60 us/row on the 8470: still over the 49 us budget. Cheaper inference buys at most 2 members, not 3-5.

batchk.py (e-1/e-5 premise: ONE 2x128 GRU core at batch K, shared weights, + Mul/Reshape/MatMul tail):
  K=1/2/4/8: 41.8 / 50.3 / 61.7 / 98.0 us/row here (~2.0x the 8470) -> 8470 est. ~21 / 25 / 31 / 49 core.
  -> the batch axis is cheap: K=4 views of one weight set cost ~1.5x one view. Go for e-1/e-5-style members
     (K=4 total ~37 us/row local with front-end). Distinct-weight members still pay full bytes.

pair.py (two DISTINCT-weight 2xH members in one graph, optional low-rank input x@[P1|P2] -> Split), this node:
  one_h128 44.6 (0.90 MB) | one_h128_r64 33.2 (0.72) | pair_h96 80.5 (1.14) | pair_h112_r64 81.1 (1.15) |
  pair_h112 106.4 (1.46) | pair_h128_r64 104.9 (1.44) | pair_h128_r96 114.4 (1.59) | pair_h128 122.8 (1.80)
  This node has 1 MB L2/core (8470: 2 MB), so the cliff comes earlier here; 8470 refs: pair_h96 31.6, pair_h128 56.6.
  -> pair_h112_r64 has pair_h96's bytes (~31.6 us core on the 8470 expected). Member-quality test: tuned-lr112-1.
