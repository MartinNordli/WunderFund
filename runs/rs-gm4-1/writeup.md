# rs-gm4-1: covariate-shift importance weighting (gm-4) on cons-ep6-1

Arm: robust_simple. Operator: mutation. Parent: cons-ep6-1 (gru_innov 2x128, wmse, seed 2, 6 epochs, OneCycle).
idea_id: gm-4 (human approved: a feature-based sequence weight, outside D6). Code: wt/rs-gm4-1 @ d77a284, based on 970f168 (exp/speed-1: the parent's training code plus the fast export).

## What changed
- New `src/shift_weights.py` (offline, features only, no labels):
  - **Per-sequence summaries** of train_X and vault_X. For each of the 112 columns: mean, std, mean |diff| and the fraction of rows that change, giving 448 values. They are cached in shift/summ_*.npy. Computing them took 486 s for train and 181 s for vault, mostly disk reads.
  - **Adversarial classifier:** LightGBM (15 leaves, 300 trees, lr 0.05, feature/bagging fraction 0.5/0.8, deterministic), train (label 0) vs vault (label 1), cross-fitted over 5 folds. Train sequences keep their chain-grouped OOF folds from data/dev/train_folds.npy, so neighbouring sequences of one chain never sit on both sides of a fold. Vault sequences get random folds. Every train sequence's p is out-of-fold.
  - **Weight:** w = clip(((p/(1-p)) * n_train/n_vault)^tau, 0.2, 10), then renormalised to mean 1 over the 9281 fit sequences. The n_train/n_vault factor is the prior correction, which makes the raw ratio mean ~1 on train, so the clip bounds mean what they say. Because renormalisation comes after clipping (the order the brief gives), the final weights can exceed 10.
- `src/train.py`: `loss_fn(..., seq_w)` multiplies each sequence's wmse terms by its weight, in the numerator and the normaliser both. This is a self-normalised importance-weighted wmse, so the gradient scale stays comparable to the parent's. `fit(..., seq_w)` looks up the batch weights through the loader's batch indices. Internal val now logs `val_wp` (unweighted, same metric as the parent; also used for the best-epoch pick) and `val_wp_w` (row weights |y| * w_seq).
- `src/data.py`: a `BatchLoader(return_idx=True)` option that also yields each batch's sorted sequence indices. The RNG use is unchanged, so the data order is identical to the parent's.
- `src/main.py`: `cfg.seq_weights` (path to an npy in train_ids order) is loaded, renormalised over tr_idx and logged with its ESS.
- Config: the parent's config plus `seq_weights` (shift/weights_tau0.5.npy) and `shift_tau: 0.5`. The inference graph and solution.py are byte-identical in form to the parent's fast path (diffed against cons-ema-1: same solution.py).

## Probe (CPU): classifier and weights (shift/shift.json, shift/balance.json)
- **OOF AUC 0.994.** Per fold: 0.9937, 0.9946, 0.9968, 0.9937, 0.9921. This confirms the earlier ~0.99.
- **p on train sequences**, quantiles 1/5/25/50/75/95/99%: 7e-5, 1.2e-4, 3.7e-4, 1.1e-3, 5.6e-3, 0.139, 0.643. Most train sequences look very un-vault-like.

| tau | ESS (of 9281) | share at lower clip | share at upper clip | final w: min / median / 95% / 99% / max |
|---|---|---|---|---|
| 0.25 | 5614.8 (0.61) | 21.3% | 0% | 0.526 / 0.727 / 2.50 / 4.60 / 12.2 |
| 0.5 | **2219.9 (0.24)** | 78.9% | 0.08% | 0.597 / 0.597 / 2.70 / 9.14 / 29.8 |

- **tau choice:** the ESS at tau 0.5 is 2220, which is at least 2000, so tau 0.5 was used as the brief specifies.
- **Balance check (features only).** The standardised mean difference (SMD) between vault and the weighted train summaries:
  - Mean SMD over the 448 summaries: 0.268 unweighted, 0.212 at tau 0.25, 0.202 at tau 0.5.
  - Max SMD: 0.712 unweighted, 0.542 at tau 0.5.
  - Fraction of rows where i0_p0 changes: train 0.207, weighted 0.247, vault 0.285.
  - The weighting closes only about a quarter to a half of the shift. The largest gaps are volume-level and volume-activity features (i1_v18 mean, i1_v13 mean, and the absdiff of i0_v21 and i1_v2), and some of these barely move.
- **GPU probe** (64 seqs, 1 epoch): OK.

## Training curve (internal val, 256 fold-0 train seqs, train labels)
| epoch | loss (weighted) | val_wp | parent val_wp | val_wp_w |
|---|---|---|---|---|
| 1 | 1.42571 | 0.40214 | 0.40683 | 0.42237 |
| 2 | 1.32260 | 0.41698 | 0.42341 | 0.43371 |
| 3 | 1.29838 | 0.42264 | 0.42951 | 0.44166 |
| 4 | 1.28488 | 0.42687 | 0.43439 | 0.44537 |
| 5 | 1.26862 | 0.42843 | 0.43543 | 0.44647 |
| 6 | 1.25942 | **0.42856** | 0.43598 | **0.44743** |

The loss is not comparable to the parent's, because the weighting changes the objective.

Like-for-like check: the parent checkpoint scored with the same weighted metric (shift/parent_val.py, shift/parent_val.json):

| model | val_wp | val_wp_w |
|---|---|---|
| cons-ep6-1 | 0.43598 | 0.45278 |
| rs-gm4-1 | 0.42856 | 0.44743 |
| difference | -0.0074 | -0.0054 |

The reweighted model is worse on internal val in both views. The view weighted toward vault-like sequences is the one the idea targets, and it drops too (-0.0054). The val set is only 256 sequences with a weighted ESS of 89, so this is noisy, and internal val has been a weak proxy before (L-15). Still, the direction points against the hypothesis. My reading is that an ESS of 24% throws away too much effective data for a 2x128 GRU at 6 epochs, and the regime tilt does not make up for it. The search_masked and vault_mix diagnostics from the scorer decide this run.

## Runtime
- Training: fit_s 397 s (59 s/epoch; the parent's epochs ran at 48 s on the other node). Classifier probe: ~11 min CPU, almost all of it reading the summaries; the LightGBM CV itself took a few minutes.
- Prediction: search 6 s, vault 11 s.
- Self-check (infer image, 1 search seq): **75.9 us/row**, deterministic=true, peak RSS 113 MB. This node is the shared Xeon 6248R. Per the brief's node note it times ~2.4x slower than the Xeon 8470 the budget was calibrated on, where same-graph models measured 30.5 us/row against 73 here. The inference graph is unchanged from the parent (cons-ep6-1 / cons-ema-1 measured 31-33 us/row on the 8470), so inference was not optimised. The artifact is ~0.95 MB.

## Surprises
- About 79% of train sequences sit at the lower clip at tau 0.5. The weighting is closer to "upweight the ~20% vault-like sequences ~4-50x relative to the rest" than to a smooth tilt.
- The weights shrink the covariate gap only partly. The volume-level summaries that drive the AUC stay far apart, which suggests that much of the separability is period-specific level drift that no reweighting of train can reproduce.
