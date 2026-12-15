# Snapshot from IDUN, 16 December 2026

This repository was pushed from `/cluster/home/martnal/WunderFund` on NTNU's IDUN cluster before that folder was removed.
It holds all 40 branches: `main`, the experiment branches `exp/*`, and two branches `idun-snapshot/*` with work that was uncommitted at the time.

## What differs from the folder on IDUN

- Seven arrays over GitHub's 100 MB limit were taken out of the history (one commit held them), so commit hashes from that commit on differ from the ones in the notes:

  - `runs/anomaly/ref/attr.npy` (238812128 bytes, blob 4183b935c0adb65a188426bac5b6db8f8a913a04)
  - `runs/anomaly/ref/lgb_mse.npy` (119406128 bytes, blob 614e4786dde0d0aa18a8c07138d96fc8cc77f658)
  - `runs/anomaly/ref/lgb_w.npy` (119406128 bytes, blob 17dc92fb9888ed2b7bf3c062a578b1f8c07d4c12)
  - `runs/anomaly/ref/ridge_clip.npy` (119406128 bytes, blob 984208757a2b67ffac1541eca7e71aa05ae18979)
  - `runs/anomaly/ref/ridge_raw.npy` (119406128 bytes, blob 55ccebcfa0a1313450350eee17cfaa2e1b19afee)
  - `runs/anomaly/ref/ridge_w.npy` (119406128 bytes, blob e645b00cb2808fea2212d1c0d41b50145ab02597)
  - `runs/anomaly/ref/y.npy` (119406128 bytes, blob dba6cf299b4d0bc1c0fd3c80dbc0939834b8c6b7)

- Not saved, because it was never in git: `data/` (108 GB), the worktree folders `wt/` (35 GB), run artefacts ignored by `.gitignore` (predictions, checkpoints, logs; `runs/` was 29 GB), `envs/*.sif` (4.8 GB), `cache/`, and untracked binary files (arrays, pickles).
- The competition data in `~/WunderFund_secure` was not touched and is not here.

Committed by the assistant on Martin's instruction.
