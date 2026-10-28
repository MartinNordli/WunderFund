# Leaderboard submissions

5 per day per team, and at most 2-3 used for new bests (keep half in reserve). Human rule (2026-10-28): submit
only when the expected public LB is >= 0.66, or when the comparison itself is needed to decide something. LB scores only track the
search-to-public-LB correlation. They never select parents.

| date (UTC) | experiment id | search score | public LB | note |
|---|---|---|---|---|
| 2026-10-25 | baseline-gru-s0 | 0.41658 | 0.63097 | Setup format check; runs/baseline-gru-s0/submission.zip (sha256 3065289e...). Official baseline: 0.617052 on valid. Leader at the time: 0.67406. |
| 2026-10-25..28 (reported 10-28) | cons-gm1-1 | 0.43126 | 0.64602 | runs/cons-gm1-1/submission.zip (sha256 36d27be3...); identified by model.onnx sha256 5f9c48ff... matching runs/cons-gm1-1/submission/model.onnx. LB +0.0151 vs baseline; search +0.0147 (v1 baseline 0.41658) / +0.0185 (v2 parent), masked 0.5524 vs 0.5358. Direction and size agree. |
| 2026-10-28 (submitted by the human) | xo-gm1-sig4-1 | 0.43883 | 0.64717 | runs/xo-gm1-sig4-1/submission.zip. LB +0.0012 vs cons-gm1-1, while search was +0.0076 (3-seed mean +0.006) and masked +0.0042. The innovation gain transfers to the LB at ~0.15-0.3x, unlike wmse (~1x). LB noise unknown (public LB = sample of test); open question for anomaly-hunter. |
| 2026-10-28 (ready, human submits) | full-xo-1 | in-sample (0.4587, ignore) | (pending) | LB probe: xo-gm1-sig4-1 recipe, epochs 6, seed 2, trained on train 9281 + search 1070 + valid 1873 seqs via bin/train_full (AR(1) constants also fitted on that union: 370/46/96 seqs). runs/full-xo-1/submission.zip (sha256 e687da31...). Internal val (256 train seqs, held out) 0.4388 vs cons-ep6-1 0.4360 (same seed and schedule). Compare against xo-gm1-sig4-1 LB 0.64717; per I-22 a delta < ~0.005 is not readable. |
