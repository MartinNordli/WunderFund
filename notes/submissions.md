# Leaderboard submissions

5 per day per team, and at most 2-3 used for new bests (keep half in reserve). Human rule (2026-10-28): submit
only when the expected public LB is >= 0.66, or when the comparison itself is needed to decide something. LB scores only track the
search-to-public-LB correlation. They never select parents.

| date (UTC) | experiment id | search score | public LB | note |
|---|---|---|---|---|
| 2026-10-25 | baseline-gru-s0 | 0.41658 | 0.63097 | Setup format check; runs/baseline-gru-s0/submission.zip (sha256 3065289e...). Official baseline: 0.617052 on valid. Leader at the time: 0.67406. |
| 2026-10-25..28 (reported 10-28) | cons-gm1-1 | 0.43126 | 0.64602 | runs/cons-gm1-1/submission.zip (sha256 36d27be3...); identified by model.onnx sha256 5f9c48ff... matching runs/cons-gm1-1/submission/model.onnx. LB +0.0151 vs baseline; search +0.0147 (v1 baseline 0.41658) / +0.0185 (v2 parent), masked 0.5524 vs 0.5358. Direction and size agree. |
