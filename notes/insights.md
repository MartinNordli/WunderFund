# Insights (anomaly-hunter)

Written by anomaly-hunter, 2026-10-25 (first pass). Every number comes from a script in `scripts/explore/1x_*.py`.
Raw outputs are in `runs/anomaly/*.json`. Run a script with
`bin/launch anomaly none train python scripts/explore/<script>.py`. Only train-split labels were used. The vault
mask was not read.

Measurement instruments (10_refpreds.py) are causal reference predictors, not candidates. They are fit on 450
train sequences from folds 2-4 (row stride 10), with features [x, x-x[-10], x-x[-99], i0 price-change counts
over the last 100/1000 steps]. Set A (500 fold-0 sequences, all required rows) is used for evaluation. Set B
(250 fold-1 sequences) is used only to fit post-hoc calibrations.
- `ridge_raw` / `ridge_clip` / `ridge_w`: ridge on raw t / on clip(t) / on clip(t) with weight |clip(t)|.
- `lgb_mse` / `lgb_w`: LightGBM on clip(t), unweighted / weighted by |clip(t)|.
- Unless stated, "WP" is the global score S on set A for `lgb_w` (0.366, sequence-bootstrap SE 0.009).

Ask-human items: I-11 (search split leaks through temporal adjacency), I-17 (adopting an emulated search mask; using the
mask emulator g in training), I-21 (fitting input constants, or anything else, on vault features). I-7 is answered by I-13 to I-16 (second pass, 2026-10-25, scripts 20-28, which read
data/dev/vault_mask.npy under decision D4: analysis and search-mask definition only).

---

### I-1: The metric's optimal prediction is the |y|-weighted conditional mean of clip(y). Zero-target rows are irrelevant
- evidence:
  - Algebra: WP = cov_w/sd_w with w = |clip y|. Maximising it over f(x) gives f*(x) = E[|y_c| y_c | x] / E[|y_c| | x] (up to a positive affine map), which is exactly what |y_c|-weighted MSE on y_c estimates. P(y=0|x) does not appear in f*.
  - 11_metric.py: replacing predictions on y=0 rows with N(0,5) noise leaves WP unchanged (0.3661 -> 0.3661). Zero rows are 21.7% of rows.
  - Weighted vs unweighted fit, paired over the same rows: ridge +0.0163 (SE 0.0020), LightGBM +0.0144 (SE 0.0024). That is 7-8 SE, and lgb_w beats lgb_mse at every reweighting in 16_vault_shift.py.
  - An unweighted fit shrinks predictions in zero-heavy sequences: corr(sequence zero share, std(lgb_mse)/std(lgb_w)) = +0.63.
- confidence: high
- possible use: the training objective's row weights should equal the metric weights |clip(t)| on clipped targets. Do not spend capacity predicting zero/nonzero. A separate "is zero" head adds nothing to the metric. The baseline config uses `loss: mse`, and `wmse` exists in src/train.py.
- rule status: allowed
- transfer risk: low. This is a property of the metric, not the data. The size of the gain (+0.015) was measured on weak predictors.

### I-2: Clipping hardly binds. Do not inflate prediction scale, and clipping the training targets changes nothing for a linear fit
- evidence: 11_metric.py.
  - Fitting ridge on clip(t) vs raw t: Δ = 0.0000 (SE 0.0006).
  - |pred| > 2 on < 0.06% of rows for every reference predictor.
  - A global scale factor on lgb_w gives ×0.5 0.3661, ×1 0.3661, ×1.5 0.3659, ×2 0.3646, ×3 0.3540, ×5 0.3318. Only the clipping of predictions at ±2 makes scale matter.
  - Clipped target rows are 3.1% of rows and carry 8.8% of the weight.
- confidence: high
- possible use: any global positive affine map inside ±2 is free. Ensembling or post-scaling must keep prediction magnitudes ≲1.5x natural scale. With the weighted loss of I-1, f* lies in [-2,2] by construction.
- rule status: allowed
- transfer risk: low.

### I-3: Per-sequence level is worth a lot (oracle), and the legal part (unit-group calibration) is small but significant
- evidence: 11_metric.py, starting from lgb_w at 0.366.
  - Oracle per-sequence offset gives 0.428 (+0.061), oracle per-sequence scale only gives 0.392 (+0.026), and oracle per-sequence affine gives 0.449 (+0.083). All use labels and are upper bounds only.
  - A legal per-unit-group affine map fit on set B and applied to set A gives +0.0030 (SE 0.0012) on lgb_w and +0.0043 (SE 0.0010) on ridge_w.
  - The fitted maps differ by group. The 0.657 group needs offset -0.22 (t0) / -0.27 (t1) and slope 0.73 / 0.68, so its predictions are over-dispersed and biased. The 0.125 and 0.241 groups need slope 1.00-1.07.
  - The unit group is causally identifiable from the first 99 steps (warm-up) with CV accuracy 0.998 (14_audit.py, 2000 sequences), so the calibration is deployable from the first required row.
- confidence: high (direction), medium (size on stronger models)
- possible use: per-unit-group (inferred causally) affine recalibration of final predictions. The predictor should also carry sequence-regime information, since most of the +0.06 oracle offset is not group-level (see I-4).
- rule status: allowed (uses only current-sequence rows; no seq_ix)
- transfer risk: medium. Group calibration coefficients fit on train may differ in the vault/test regime (AUC 0.99 shift). Refit them on train+valid for the final model.

### I-4: In truth only 5% of the weighted target variance lies between unit groups, but 33% of the reference predictor's covariance comes from there
- evidence: 11_metric.py, exact decomposition of the weighted covariance on t0.
  - Truth (y with itself): 5.0% between groups, 5.5% between sequences within group, 89.5% within sequence.
  - lgb_w: 33.4% between groups, 6.5% between sequences, 60.1% within sequence.
  - Predicting only the group's weighted mean (fit on B) gives 0.229. Predicting only the oracle per-sequence weighted mean gives 0.331.
  - lgb_w with its per-sequence mean removed gives 0.272. Adding back the group mean gives 0.355, against 0.366 for the full predictor.
- confidence: high
- possible use: about two thirds of the currently achieved WP is "level" (group and sequence means). Headroom is in within-sequence signal (the oracle within share is 89.5%). Report a within-sequence-demeaned score as a diagnostic, so that level gains and signal gains are not confused.
- rule status: allowed
- transfer risk: the vault has a different group mix (I-5), so the level share of the score differs on vault/test.

### I-5: The unit group is a predictability regime. Large-unit sequences carry half of the residual error
- evidence:
  - WP within each group (11_metric.py): 0.536 (u = 0.125), 0.441 (0.241), 0.274 (0.469), 0.200 (0.657).
  - k0+k1 distribution (12_cost.py): the 0.657 group is 64% -1 and 29% -2. The 0.469 group is 46% / 36%. In the 0.125 group it spreads from -8 to +8 (12% at -3, 15% at -2, 10% at |ks| ≥ 8). Large unit = coarse tick relative to volatility, where t is dominated by the spread crossing.
  - Error concentration after the optimal global affine map: the 0.657 group holds 41% of rows, 44% of the weight and 50% of the weighted squared error, with within-group R² 0.08 against 0.40 for the 0.125 group.
  - Reweighting set A to the predicted vault mix alone raises 0.366 to 0.416 (+0.050).
- confidence: high
- possible use: report search scores per group and vault-mix-reweighted, as the explorer recommended. Measured gains in the 0.469/0.657 groups are where most absolute error is. Gains in the 0.125/0.241 groups are worth more on vault/test because those groups make up 40% of vault against 23% of train.
- rule status: allowed
- transfer risk: the vault mix is predicted (classifier accuracy 0.9995 on train), not observed.

### I-6: Predictability rises steeply with book activity, and the vault is far more active. Covariate shift explains about +0.08 of the 0.417 -> 0.617 gap
- evidence:
  - WP by quintile of the i0 price-change count over the last 1000 steps (11_metric.py): 0.231, 0.305, 0.341, 0.425, 0.514. The bottom quintile holds 24% of the error against 21% of the weight. Rows with no price change in the last 100 steps (20% of rows) score 0.250.
  - Vault rows (16_vault_shift.py): 19.8% fall in train's top activity decile and 4.9% in the bottom decile. The i0 price changes on 29.4% of vault steps against 21.9% of train steps (15_event_shares.py).
  - Reweighting set A to vault's joint (unit group × activity decile) distribution: lgb_w 0.366 -> 0.435, ridge_w 0.342 -> 0.410, lgb_mse 0.352 -> 0.420.
  - Scaled to the GRU (0.4166 × ratio), the implied vault all-rows GRU score is about 0.495. The remaining gap to the masked 0.617 (about +0.12) is attributable to the mask or to concept shift.
  - Update (I-15): the mask itself accounts for most of the gap. The mask prefers some of the same rows the shift
    adds (unit groups, activity), so the covariate-shift effect and the mask effect are not additive.
- confidence: medium. Reweighting assumes the same conditional relation in vault.
- possible use: covariate shift alone predicts a large vault/search gap, so search gains will not translate 1:1. A search score reweighted to vault's (unit, activity) mix is a cheap closer proxy (the per-row weights come from features only).
- rule status: allowed. It uses vault features only, no labels and no mask.
- transfer risk: the test regime is unknown. The vault is a separate period (I-11).

### I-7: [superseded by I-13 to I-16] What is_scored could select. Train-row subsets with a 1.2-1.5x WP lift exist, but no feature event matches the 9.47% share
- status update (second pass): the mask was published to data/dev under D4 and has been characterised directly. The
  hypotheses below are kept for reference only. Single events lift P(scored) by at most 1.7x (I-14). The mask is a
  soft, multi-feature selection that explains most of the gap (I-15).
- evidence: 11_metric.py and 17_epoch.py (WP of lgb_w on train subsets; all-rows 0.366, a random 9.5% subset 0.364).
  - Causal (feature-based) subsets:
    - i0 price changed this step: 0.444 (20.6% of rows)
    - i1 price changed: 0.471 (10.2%)
    - i0 trade group changed without a price change: 0.459 (13.0%)
    - a5 sentinel: 0.482 (12.8%)
    - i0 prices ≠ i1 prices: 0.449 (52%); i0 = i1 prices: 0.278
    - a7 sentinel: 0.397
    - first row of a price epoch: 0.444; ≥ 100 steps since the last change: 0.250
  - Label- or future-based subsets:
    - t0 changes at the next step: 0.563 (7.4% of rows)
    - steps to the next i0 price change in 1-10: 0.49-0.55
    - epoch length 2-10: 0.49-0.52
    - max|t| ≥ 1.5: 0.420
    - both k ≠ 0: 0.375
    - max|t| < 1: 0.478
  - Step-based subsets: step < 1000: 0.380; step ≥ 18000: 0.367; step % 10 = 0: 0.365 (no step effect).
  - Vault shares of feature events (15_event_shares.py; target 9.47%): i0 trade-price change without book change 9.8%, i0_dv change without price change 10.7%, a5 sentinel 10.8%, i1 price change 12.7%. None is exact.
- confidence: low (hypotheses only)
- possible use: if the mask favours "moments" around book or trade events (lift about 1.2x, matching the about 0.12 unexplained in I-6), training weights or validation masks could emphasise them. The FAQ warns that the test mask is hidden and that robustness across moments matters.
- rule status: ask human. The competition publishes the valid mask (FAQ: "The validation mask is public"), so analysing it is legal under the competition rules, but it is sealed by project protocol. Confirming requires either unsealing mask statistics (scored share by step, by i0/i1 price-change rows, by steps-to-next-change, by unit group) or a scorer mode that reports masked-vault WP of a reference predictor on these subsets.
- transfer risk: high. The test mask may be drawn differently, and the private LB uses a separate dataset.

### I-8: The cost part c is not a function of the visible book state. The metric rewards c and d in the natural 1:1 mix
- evidence: 12_cost.py (200 sequences; within-sequence out-of-sample R², means fit on even 500-step blocks).
  - R² of k0+k1 given the exact current i0 price vector: median 0.154. Adding the dp vector: 0.138. k0 alone: 0.010. The i0 price vector at s+H alone: ≈ 0 for every H = 10-1000. The joint (now, s+H) key: 0.12-0.14, no gain over now.
  - Mean k0+k1 is -0.89 when the i0 and i1 price vectors are equal and -1.15 otherwise; -0.69 when a7 is the sentinel and -1.25 otherwise.
  - 11_metric.py: refitting the weights of ĉ = (p0+p1)/2 and d̂ = (p0-p1)/2 gives (1.02, 0.93) for t0 and (0.99, 0.93) for t1. The gain is -0.0002 (SE 0.0002), so the 1:1 mix is already optimal.
  - ĉ alone scores 0.255 and d̂ alone 0.271. Pearson(ĉ, c) = 0.449 and Pearson(d̂, d) = 0.242.
- confidence: medium (exact-key R² is a lower bound on what the book state explains)
- possible use: c depends on more than the instantaneous price codes: history, the a-features, and the i0 = i1 coincidence. Predicting t0 and t1 directly, or through c and d, is equivalent for the metric. No re-mixing post-processing is needed.
- rule status: allowed
- transfer risk: low.

### I-9: Targets are piecewise-constant on i0 price epochs. They change only on steps where the i0 price vector changes
- evidence:
  - 12_cost.py: 99.997% of k0+k1 changes (and of k0 changes) fall on an i0 price-change step.
  - 17_epoch.py: 59.5% of i0 price changes change t0 or t1 (35.9% change t0, 37.0% change t1).
  - WP by steps since the last change: 0.444 (0), 0.430 (1), 0.411 (2-4), 0.393 (5-9), 0.395 (10-29), 0.350 (30-99), 0.250 (≥ 100).
  - A causal running mean of the prediction within an epoch lowers WP from 0.366 to 0.341. The latest within-epoch information beats averaging, even though the target is constant.
  - 31% of lgb_w's within-sequence prediction variance is within epochs.
- confidence: high
- possible use: event time (i0 price-change count, steps since the last change, epoch index) is the natural clock of the target. It is consistent with the explorer's "fixed horizon in event time". Smoothing predictions inside an epoch is harmful.
- rule status: allowed (all causal)
- transfer risk: low. The structure comes from the target construction.

### I-10: There is no bid/ask mirror symmetry usable for augmentation. i0 and i1 share one encoding, and i1 does not lead i0
- evidence: 13_symmetry.py (ridge fit on 250 sequences and evaluated on 120; direct WP 0.322 for t0 and 0.307 for t1).
  - Mirror candidates, each applied to a t0 model to predict t1:
    - swap bid/ask by index: WP 0.073
    - swap with negated prices: -0.004
    - distribution-matched pairing: 0.070
  - Bid/ask columns are only loosely distributional mirrors: matched quantile distance 0.20 against a 0.54 median over all pairs. Most columns are not sign-symmetric (|q(x)+q(-x)| up to 3.9).
  - Distribution matching gives the identical bid/ask pairing for i0 and i1, so both use the same column transform.
  - Swapping i0 and i1 inputs in the t0 model keeps WP 0.173 of 0.322.
  - Lead-lag: the lift of an i0 price change at s+lag after an i1 change at s is ≤ 1.03 for lags 1-50, so there is no lead. It is 0.66-0.87 when i0 changes 1-10 steps before i1, a mild anti-coincidence.
- confidence: medium for the mirror (only linear tests), high for the lead-lag.
- possible use: do not use bid/ask mirror augmentation or TTA with t0/t1 swap. i0/i1 swap augmentation is at best partial: the i1-as-i0 transfer keeps about half the signal.
- rule status: allowed
- transfer risk: the mirror might hold under an unknown nonlinear column map that was not tested.

### I-11: [ask human] Sequences are consecutive cuts of continuous streams. Search sequences are temporal neighbours of train sequences, while the vault is a separate period
- evidence: 14_audit.py, 18_adjacency.py, 19_adjacent_levels.py.
  - About 87% of sequences have a last row within 2x the typical lag-1 L1 distance of another sequence's first row. 84% of these nearest first rows have exactly the same i0 price vector, against 17% for random pairs.
  - Strict matches (clear winner, < 2x typical distance): 4539, all with distinct successors, forming chains of up to 15 sequences (300k steps).
  - For matched train pairs, t0 at A's step 19999 equals t0 at B's step 0 in 99.1% of pairs (random 11.3%), with corr 0.9997. Unit-group agreement is 100% (random 37%).
  - Split combinations of strict matches: train->train 3241, train->search 372, search->train 357, vault->vault 533. There are 0 train/search<->vault matches, against 542 + 59 + 408 + 45 expected at random.
  - 55.7% of search sequences have a matched train neighbour.
  - Adjacent sequences share volatility: corr of per-sequence t0 std is 0.51 for neighbours against 0.09 for random same-unit pairs. Their levels add little beyond the unit group (corr of weighted mean 0.45 vs 0.39).
  - Exact duplicate rows across sequences: 0 of 49.9M hashed rows (steps 0-1999 and 18000-19999 of every sequence), so sequences abut but do not overlap.
- confidence: high
- possible use:
  - (a) The search score is optimistic relative to vault/test. A model can learn period- or instrument-specific regime (volatility) from a search sequence's train neighbours, and the vault and test periods do not have them. This can reward memorisation. Random OOF folds have the same issue.
  - (b) Chain-grouped folds, or a check of search scores on sequences without train neighbours (44% of search), would remove it.
  - (c) Joining sequences or carrying state across them at inference is forbidden.
- rule status: (c) forbidden. (a) and (b) are ask human, because notes say "Never re-split". A diagnostic split of the existing search set into with- and without-neighbour sequences needs no re-split.
- transfer risk: the test period is unknown. It may be adjacent to the vault period, to neither, or partly to train.

### I-12: Audit of step index, sentinels, seq_ix and row order: nothing exploitable, nothing alarming
- evidence:
  - Step: WP and error share are flat over five 4000-step bins (R² 0.12-0.14 for t0 and t1, 11_metric.py). Subsets step < 1000 and step ≥ 18000 score 0.380 and 0.367.
  - Sentinel (-5.1993) share is flat in step (14_audit.py). In train, a5/a6/a7 are 14.4/13.3/35.9% in steps 0-99 and 13.2/12.9/35.7% in steps 10k-20k. The vault has more a7 sentinels (43%) and fewer a5 (11%). As a row flag, a7 sentinel rows score 0.397 vs 0.335 and a5 sentinel rows 0.482.
  - corr(train seq_ix, unit-group indicator) ≤ 0.017 in absolute value.
  - The unit group is identifiable from steps 0-98 alone with CV accuracy 0.998 (n = 99), 0.9975 (300) and 0.9985 (3000).
  - i0 bid and ask prices change together (bid-only 0.5%, ask-only 0.5% of steps; 15_event_shares.py).
- confidence: high
- possible use: no step-based features are needed. Sentinels are informative flags rather than magnitudes, as the explorer noted. Unit-group information is available from the first required row.
- rule status: allowed (seq_ix is not used and must not be)
- transfer risk: low.

---
Second pass (2026-10-25): what is_scored selects. Scripts 20-28 read `data/dev/vault_mask.npy` (D4: analysis and search-mask
definition only) and vault/search features. Only train labels were used. Vault and search labels were not touched.
"GRU" is runs/baseline-gru-v2-s0. Its "held-out train" rows are the 256 train sequences it never trained on (its
internal validation set, `src.main.split_indices`). They were re-predicted out-of-sample into `runs/anomaly/gru_val_preds.npy`.

### I-13: The official mask is not a step grid, not a warm-up artefact and not a function of the targets. It is a bursty, per-sequence-variable selection inside i0 price epochs
- evidence:
  - 20_mask_quick.py:
    - 3,528,273 scored rows. None fall in steps < 99, and step 99 already has share 0.10, so there is no warm-up gap.
    - Share per 1000-step block is 0.087-0.098, and step mod 2/5/10/100/1000 is uniform (0.100 per residue mod 10).
    - Per-sequence share ranges from 0.48% to 60% (5/50/95%: 1.7/7.8/23%). Every sequence has scored rows.
    - Scored runs are short and clustered: run length median 2, 95% 13, max 1632. Gap median 5, 95% 163, max 7880.
  - 21_mask_events.py: 65% of required rows lie in i0 price epochs with no scored row, 3.3% in fully scored epochs, and 31% in partly scored epochs. Targets are constant on epochs (I-9), so the mask is not a function of (t0, t1) alone.
  - 23_mask_epoch.py: lag-1 correlation of the mask is 0.78 for pairs inside one epoch against 0.56 for pairs that straddle a price change. That is still well above 0 at lag 30 (0.37 vs 0.17).
  - 24_mask_fingerprint.py: label rules on held-out train fail to reproduce the vault fingerprint. The rules tried are top 9.47% of |d|, |c|, max|t|, |t0|+|t1| and |t0|, global or per sequence. Each gives lag-1 same-epoch correlation 1.00 (vault 0.78) and an SMD of the GRU's |dir| prediction of 0.08-0.23 (vault +1.14). The |c| rules give a cost-prediction SMD of -1.5 against +0.27 for the vault.
- confidence: high
- possible use: the test mask, if drawn the same way, selects "moments" with no dependence on step index. No step or position trick exists, and the mask cannot be reproduced from labels.
- rule status: allowed
- transfer risk: the test mask may use a different draw, but the FAQ describes the valid mask as "one useful validation setup based on a selected subset of moments", which suggests the same procedure.

### I-14: No deterministic rule exists. P(scored) is a smooth function of a slow regime state (a3, a2), of i1 activity versus i0 quietness, and of the predicted direction magnitude
- evidence:
  - 21_mask_events.py: the best single events lift P(scored) to only 0.164 against a base of 0.0947. They are an i1 price change 1 step ago, an a5 sentinel, and an i0 trade-volume change at s or s+1 (0.157). On an i0 price-change row itself P(scored) is 0.0756, below the base.
  - P(scored) falls with steps since the last i1 change: 0.162 at 0, 0.095 at 20, 0.059 at 100, 0.017 at ≥ 300.
  - 25_mask_profiles.py, within-sequence deciles from bottom to top:
    - GRU |p0-p1|/2: 1.3% to 40.4%
    - a3: 2.8% to 21.6%
    - a2: 5.6% to 17.9%
    - i1 price changes in the last 20 steps: 5.9% to 17.5%
    - i0 price changes in the last 100 steps: 13.6% to 3.1% (falling)
  - Global a3 deciles go from 0.7% to 23.9%.
  - Across sequences, the share rises with i0 activity (Spearman +0.53) and falls with the i0 = i1 price share (-0.46).
  - By predicted unit group, the mean share is 12.5% (0.125), 7.8% (0.241), 3.3% (0.469) and 12.4% (0.657). Scored rows are therefore 28/15/8/49% by group, against 21/19/23/37% of vault rows.
  - 22_mask_classifier.py: within-sequence SMD of scored rows is a3 +0.62, a2 +0.43, i0_dp0 +0.37, a5 -0.36, a4 -0.33 and i0_p4 -0.29. LightGBM is_scored classifiers, grouped by sequence and fit on 300 vault sequences, scored on 200 others:
    - per-sequence rates only: AUC 0.646
    - causal row features: AUC 0.898, AP 0.537
    - adding future diffs and until-next counts: AUC 0.903, so the future adds almost nothing
  - 26_mask_emulate.py: a vault-fitted emulator g, fit on 600 sequences and evaluated on 300 held-out sequences:
    - g_A (raw features): AUC 0.8975, AP 0.554. At a top-share threshold, precision 0.557 and recall 0.488. As a Bernoulli(g) draw, expected precision 0.357 and recall 0.343. Calibration sum(g)/sum(mask) is 0.96, and the per-sequence share correlation is 0.91.
    - g_B (raw features + GRU prediction features): AUC 0.931, AP 0.660, precision 0.637 and recall 0.565 at the threshold.
- confidence: high (drivers), medium (the meaning of a3/a2 is unknown; it may be a volatility or regime EMA)
- possible use: the selection behaves as if moments were chosen by a hidden "signal-strength" or volatility variable that our features and a sequence model partly recover. g_B beats g_A because the GRU's history aggregation recovers more of it. No exact rule is available. A search mask has to be an emulation (I-17).
- rule status: allowed (analysis)
- transfer risk: medium. The emulator is fit on the vault period. If the hidden test mask uses the same procedure on another period, the conditional P(scored | features) should transfer better than the raw shares do.

### I-15: The mask explains most of the gap between the all-rows search score (0.41) and the masked vault score (0.617). Emulated-mask rows lift the GRU's held-out train WP from 0.407 to 0.54-0.62
- evidence: 26_mask_emulate.py, GRU on its 256 held-out train sequences with train labels:
  - all required rows: 0.4068; reweighted to the vault's unit mix: 0.4563; random 9.47% subset: 0.4053
  - soft mask g_A (metric weight × g): 0.5352, gain +0.129 (sequence-bootstrap SE 0.009). Bernoulli(g_A) draws: 0.5362 ± 0.0007.
  - g_A plus the scored-row unit mix of the vault: 0.5837
  - soft g_B: 0.6215, gain +0.215 (SE 0.009). With the scored-row unit mix: 0.6502.
  - Deterministic top rows (vault threshold): 0.612 (A) and 0.687 (B). These over-select relative to the official mask.
  - Per unit group, soft A vs all rows: 0.668 vs 0.575 (0.125), 0.549 vs 0.504 (0.241), 0.522 vs 0.378 (0.469), 0.375 vs 0.260 (0.657).
  - The official masked vault score of the GRU is 0.617. The emulations bracket it (0.58-0.65), so the remaining unexplained part is within about ±0.04.
- confidence: medium-high. The emulator transfers from vault to train features, and any label dependence of the mask beyond features cannot be checked without vault labels.
- possible use:
  - (a) The all-rows search score understates the absolute level by about 0.13-0.21. The masked metric is a different, higher signal-to-noise target. This explains the I-6 residual.
  - (b) Only the scorer can check label dependence: compare the GRU's vault WP on the official mask with its vault WP on a Bernoulli(g) mask from vault features. If they match, the mask is feature-driven.
- rule status: allowed (analysis). Check (b) touches vault labels through bin/score and needs an orchestrator decision.
- transfer risk: the private test mask is hidden. If it is drawn differently, for example uniformly, all-rows search is the right proxy. The FAQ explicitly warns against overfitting the visible valid mask.

### I-16: The emulated mask preserves the ranking of very different predictors but shrinks the "level" and "|y|-weighting" gains measured on all rows
- evidence: 28_mask_ranking.py, same 256 held-out train sequences. Values are paired Δ WP (sequence-bootstrap SE), given as all rows / soft g_A / soft g_B.
  - GRU - ridge_w: +0.078 (0.006) / +0.078 (0.005) / +0.088 (0.006)
  - blend(GRU, ridge_w) - GRU: -0.012 (0.003) / -0.011 (0.002) / -0.012 (0.002)
  - ridge_w - ridge_u (I-1 weighting gain): +0.0125 (0.0026) / +0.0098 (0.0023) / +0.0022 (0.0024)
  - GRU per-sequence demeaned - GRU (value of the per-sequence level): -0.048 (0.004) / -0.044 (0.003) / -0.031 (0.002)
  - GRU × 1.5 - GRU: +0.0004 / +0.0010 / +0.0010 (SE 0.0001)
  - Absolute WP for ridge_u / ridge_w / GRU: all rows 0.316 / 0.328 / 0.407; g_A 0.448 / 0.458 / 0.535; g_B 0.532 / 0.534 / 0.622
- confidence: medium (two emulations, one fixed set of 256 sequences)
- possible use:
  - Large architecture-level differences rank the same with or without the mask.
  - Gains that come from sequence level (I-3, I-4) or from |y| weighting (I-1) are worth less on mask-like rows. With g_B the weighting gain falls to 1 SE. Report both the all-rows and the masked search score, and treat a candidate whose gain vanishes under the mask with care.
  - Mild prediction up-scaling is not harmful on masked rows (×1.5 +0.001), unlike the all-rows finding in I-2. It is still too small to matter.
- rule status: allowed
- transfer risk: same as I-15.

### I-17: [ask human] Candidate search mask built (emulated, 8.3% of required rows). Adopting it, and any training use of g, needs a decision
- evidence: 27_search_mask_candidate.py ->
  - runs/anomaly/search_mask_candidate.npy, bool [1070, 20000]. It is one Bernoulli(g_A) draw (seed 2701) and False on steps < 99.
  - 1,773,715 scored rows, share 8.33%. The vault share is 9.47%; search is train-like and less active.
  - Per-sequence share 5/50/95%: 2.0/6.4/21.5% (vault 1.7/7.8/23.5%). Flat by step (0.079-0.085 per 2000 steps).
  - Runs are shorter than the official ones (median 1 vs 2), because the draw is row-independent given features.
  - The soft weights g_A are in search_mask_candidate_p.npy (float16).
  - Variant B uses the baseline GRU's search predictions as extra inputs: search_mask_candidate_B*.npy, share 8.35%.
- confidence: medium (as an emulation: AUC 0.90 / 0.93 on held-out vault sequences)
- possible use:
  - (a) Score search on both all required rows (primary, unchanged) and this mask (secondary diagnostic). The masked score tracks the vault/LB level and reveals level- or weighting-driven gains that do not survive the mask (I-16).
  - (b) Prefer variant A for a frozen mask. It depends only on raw features. B ties the mask to one model's confidence, which would favour candidates that agree with the baseline about where the signal is.
  - (c) Re-weighting training rows by g, or training on mask-like rows, would align the objective with the masked metric.
- rule status:
  - (a) and (b): ask human / orchestrator. D4 allows defining a search mask, but eval/search_mask.npy is frozen.
  - (c): ask human. g is fitted on the vault mask, and D4 forbids the mask as a training target. Using a mask-derived weight is not the same thing, but it is close, and the FAQ warns that the test mask is hidden ("aim for reliable predictions at all required moments").
- transfer risk:
  - Search sequences are train-period, so the conditional P(scored | x) learned on the vault period is applied out of period.
  - The Bernoulli draw adds about 0.001 of draw noise to absolute scores (I-15 sd over 5 draws: 0.0007), and none to paired comparisons on the frozen draw.
  - If the test mask is not vault-like, the masked search score would mislead. Keep all-rows search as the primary criterion.

---
Third pass (2026-10-28): why the innovation gain (cons-gm1-1 -> xo-gm1-sig4-1) transferred weakly to the public LB.
Scripts 30-33. Features and stored predictions for search/vault; labels only for train (the 256 internal-val sequences =
first 256 of fold 0, which no run trained on but every run used for its best-epoch choice). Arrays:
runs/anomaly/innov_shift_acc.npz (per-sequence accumulators), runs/anomaly/val_preds_12.npy (12 models x 256 val seqs,
CPU re-prediction, parity vs stored vault preds <= 1e-5, all-rows val WP equals each train_meta best val_wp), and
runs/anomaly/innov_adv.txt (row-level train-vs-vault booster). Results: runs/anomaly/innov_shift.json and val_gain_reweight.json.

### I-18: The innovation inputs are moderately shifted on vault, but less than the raw inputs. The shift is mostly "more events of the same size"; only i1 volume innovations are genuinely larger
- evidence: 31_innov_shift_report.py (train sample 600 seqs, all 1070 search, all 1873 vault; constants of runs/xo-gm1-sig4-1/submission/input_constants.json).
  - Row-level train-vs-vault classifier AUC (sequence-split halves): raw x 0.928, innovations e 0.896, 3 bits + activity 0.636, all 0.928. In the joint model e carries 9.7% of the gain; the top features are raw i1_v18, the activity count, i1_v13, i1_v17, a3.
  - Event bits, train / search / vault: i0 price change 0.203 / 0.227 / 0.293, i1 price change 0.101 / 0.096 / 0.128, i0 trade change 0.328 / 0.349 / 0.382.
  - i0 price innovations: std 1.04 / 1.13 / 1.20 (e.g. i0_p0), but the rms on change rows is the same (2.24 train vs 2.21 vault). The larger std is the higher change rate.
  - i1 volume innovations: std ratio vault/train 1.41 (group mean; i1_v16 1.50, i1_v18 1.49), rms on change rows 1.00 -> 1.33 (i1_v18), clip share at +-5 0.78% -> 1.89% (2.4x). These are the most shifted e columns (KS 0.22 for i1_v18, against KS 0.27 for raw i1_v18).
  - Rows with >= 1 clipped innovation: 18.4% train, 18.3% search, 26.3% vault; clipped columns per row 0.67 / 0.66 / 1.04.
  - Lag-1 autocorrelation of e (group means) is unchanged: i0_p -0.239 vs -0.241, i1_p -0.198 vs -0.194, i1_v -0.159 vs -0.200.
  - Search matches train on every e statistic (KS train-search 0.012-0.032 by group).
  - Mechanical side note: on unchanged rows e_j = ((1-phi_j) x_j - c_j)/sigma_j, a rescaled level (gain 3.3 for i0 prices). It carries only 4-5% of the e energy for prices, so the e pathway does not double the raw level shift.
- confidence: high
- possible use: the innovation pathway is not more out of distribution than the raw pathway that every model already uses. If anything needs vault-scale robustness, it is the i1 volume block (raw and innovation).
- rule status: allowed (features only)
- transfer risk: the test period is unknown; vault is the only shifted-period sample.

### I-19: xo-gm1-sig4-1's vault predictions do not extrapolate. They diverge from cons-gm1-1 slightly less on vault than on search, and half of the divergence is seed noise in both
- evidence: 31_innov_shift_report.py (Gram matrices of 12 models' stored predictions, required rows, mean over t0/t1).
  - corr(xo, cons-gm1-1): search 0.940, vault 0.947. sd(delta)/sd(parent): 0.349 vs 0.328. Prediction sd ratio 1.007 vs 0.995. Same pattern at seeds 0 and 1 (0.937 / 0.943, 0.938 / 0.943) and for innovations on the mse trunk (0.949 / 0.953).
  - Reference deltas: seed-to-seed (rev-gm1-s0 vs cons-gm1-1) sd 0.225 search / 0.213 vault; wmse loss change 0.781 / 0.785.
  - Cross-seed consistency of the innovation delta (corr of (xo_s - gm1_s) between seeds): 0.44-0.49 on search and 0.46-0.47 on vault. For the wmse delta it is 0.89-0.90 and 0.91-0.92. So about half of each innovation model's change is model-specific (seed) and half is systematic, identically on both splits.
  - Where the divergence lives: largest in the 0.469 unit group (0.424 search / 0.449 vault) and in the least active third of sequences (0.378 / 0.428). Smallest on officially scored vault rows (0.214, vs 0.352 on unscored vault rows; seed delta 0.139 vs 0.229) and on g_A-weighted search rows (0.284). Rows with 8+ clipped innovations diverge no more than rows with none (0.36 vs 0.32-0.35).
  - |e_j| vs squared delta: the strongest row correlations are i1 volume innovations, 0.08-0.09 on search and 0.10-0.12 on vault. That is the only place where vault is mildly worse.
- confidence: high
- possible use: "vault prediction divergence vs search divergence" is a cheap label-free extrapolation check. Here it is negative: the weak LB transfer is not explained by the model behaving erratically on vault-period inputs.
- rule status: allowed (stored predictions only)
- transfer risk: low for the finding. The check cannot detect a pathway that is smooth but wrong on the new period.

### I-20: The innovation gain shrinks under mask-like weighting more than the wmse gain does (0.5-0.8x vs 0.6-1.0x). The scorer's masked diagnostic already forecast weak transfer, and LB noise covers the rest
- caveat on where: on val the gain is larger on quiet rows (activity < 50: 1.49x, but SE 0.007) and shrinks under the vault unit mix (0.82x). On search, though, the per-unit innovation gains are largest in the 0.125 group (+0.015 vs +0.006-0.010). So the row type is not pinned down. Only the mask-weighted shrinkage replicates on both.
- evidence: 33_val_gain_reweight.py (256 internal-val seqs, train labels, paired gains, sequence-bootstrap SE in brackets; "mean3" = mean over seeds 0/1/2).

  | weighting (row ESS) | innovation gain, mean3 | innovation, seed 2 | wmse gain, mean3 | inn ratio to all | wmse ratio |
  |---|---|---|---|---|---|
  | all rows (1.00) | +0.0094 (0.0018) | +0.0097 | +0.0202 (0.0022) | 1.00 | 1.00 |
  | vault unit mix (0.83) | +0.0077 | +0.0070 | +0.0195 | 0.82 | 0.97 |
  | vault unit x activity (0.72) | +0.0078 | +0.0070 | +0.0206 | 0.83 | 1.02 |
  | soft g_A (0.31) | +0.0077 | +0.0070 | +0.0156 | 0.82 | 0.77 |
  | g_A x scored-row unit mix (0.18) | +0.0062 (0.0015) | +0.0050 | +0.0162 | 0.66 | 0.80 |
  | soft g_B (0.22) | +0.0048 (0.0011) | +0.0043 | +0.0127 | 0.51 | 0.63 |
  | row density ratio vault/train (0.12) | +0.0116 (0.0029) | +0.0110 | +0.0213 | 1.23 | 1.05 |
  | activity < 50 changes / 1000 steps (0.19) | +0.0140 (0.0069) | +0.0136 | +0.0174 | 1.49 | 0.86 |
  | activity >= 200 (0.36) | +0.0086 | +0.0081 | +0.0225 | 0.91 | 1.11 |
  | >= 1 clipped innovation (0.18) | +0.0073 | +0.0084 | +0.0148 | 0.78 | 0.73 |

  - Under every vault- or mask-like weighting except the noisy density ratio, the innovation gain shrinks more than the wmse gain (relative ratio 0.81-0.85). The density-ratio weight has 12% ESS and does not resolve anything.
  - The scorer's own emulated-mask diagnostic already showed the same: innovations masked/all = +0.0042/+0.0076 = 0.55 at seed 2 and 0.77 as the 3-seed mean, against 0.91 for wmse (+0.0168/+0.0185).
  - Expected public-LB gain of xo vs cons-gm1-1: seed-2 search +0.0076 x 0.55-0.66 = +0.004-0.005, or +0.003-0.004 starting from the selection-bias-corrected 3-seed mean +0.0062. Observed: +0.0012.
  - LB noise proxy: the paired SE of the innovation difference under soft g_A at 256 seqs, scaled by sqrt(n): 0.0014 / 0.0010 / 0.0007 for 493 / 985 / 1970 public sequences. The chain correlation (x2.2, D2) and a binary 9.5% mask instead of soft weights (ESS 0.095 vs 0.31) push it up to roughly **0.002-0.004** for a public LB of a quarter to half of test. The shortfall (~0.003) is about 1 LB SE. The wmse step (+0.015) was 4-7 LB SE and is the only informative LB comparison so far.
- confidence: medium. 256 sequences, internal val also chose each model's best epoch (the innovation models peak early, so their val gain is the most optimistic), and the LB noise is a proxy.
- possible use:
  - Read search gains through the masked/all ratio. A gain that shrinks under the emulated mask while the parent's gains do not (here 0.55-0.77 vs 0.91) should be expected at 0.5-0.8x on the LB.
  - Treat public-LB differences under ~0.005 between related models as noise (about 1-2 SE). Do not estimate a transfer ratio from one such pair; "0.15-0.3x" is not a measured ratio.
  - The existing scorer diagnostics (search_masked, search_by_unit) were enough to forecast this. No new label-free diagnostic beat them: the row-level density-ratio reweighting is too noisy, and the unit-mix reweight shrank the gain on val (0.82x) but not on search (search_vault_mix +0.0072, 0.95x).
- rule status: allowed (train labels, features, D4 emulator for analysis only)
- transfer risk: medium. If the test mask or period is not vault-like, the all-rows ratio applies instead.

### I-21: [ask human] Refitting the innovation constants on train + vault features would mainly rescale the i1 volume innovations; little is expected from it, and it would spend vault independence
- evidence: 31_innov_shift_report.py. Vault/train e std ratio by group: i1_v 1.41, i0_v 1.21, i0_p 1.17, i1_p 1.09, i0_dv 0.87, dp groups 0.98-0.99, a 0.99. The i0 price per-change size is unchanged (I-18). Vault is 16% of the train+vault sequences, so pooled sigmas would move by at most about 1.06x for i1_v and less elsewhere. The model shows no extrapolation on vault (I-19).
- confidence: medium
- possible use: (a) The expected gain is small. The innovation pathway is not the bottleneck for the shifted period. (b) For a final train+valid retrain, refit the constants on the same rows the model trains on, so inputs and weights stay consistent.
- rule status: ask human.
  - Competition rules allow training on valid, features included.
  - D4 limits the vault *mask* to analysis and search-mask definition ("never as a training target or for fitting on vault rows"). Whether unsupervised constants fitted on vault *features* count as "fitting on vault rows" is unclear.
  - Under protocol, any statistic fitted on vault rows makes the sealed vault score transductive, so it is no longer clean for final selection.
  - Do it only together with the human's train+valid retrain decision, after final selection on the sealed vault.
- transfer risk: the test period may differ from both train and vault. Pooled constants hedge, vault-only constants do not.

### I-22: Selection implications. The all-rows search score is the right significance test, but it overstates LB gains that live in quiet or large-unit rows. Retraining on train+valid is the only lever that adds shifted-period data
- evidence: I-6, I-15, I-16, I-20 and the two LB points (submissions.md).
  - wmse: all-rows +0.0185, masked +0.0168 (0.91x), LB +0.0151 (~0.8-1.0x).
  - innovations: all-rows +0.0076, masked +0.0042 (0.55x), LB +0.0012, within about 1 LB SE of the 0.55x forecast.
- confidence: medium (two LB points)
- possible use:
  - (c) Keep all-rows search plus the paired chain CI as the significance gate (lowest noise). As the expected size on LB/test, use the masked search gain, and use the more conservative of the two when an LB submission must clear a threshold (e.g. the >= 0.66 rule).
  - (c) Flag candidates with masked/all < 0.7 as "train-period-weighted".
  - (c) Do not let single LB deltas under ~0.005 move beliefs.
  - (b) Retraining on train+valid adds 1873 sequences from the only labelled shifted-period sample. Vault is more active (i0 price change 29% vs 20%) and has more small-unit sequences (21/19/23/37% vs 13/12/32/43%). That is the row type where the current gains transfer best and where the masked metric puts weight.
  - (b) Once retrained on valid, the vault can no longer select. Freeze the recipe (epochs, best-epoch rule) on train-only runs first. The innovation models peak at epoch 5-6, so a fixed epoch count is needed without internal val.
- rule status: (c) allowed. (b) is allowed by the competition rules ("Retraining for final submissions may include the valid sequences"); the human decides, as already pending.
- transfer risk: the private LB uses a separate hidden dataset. Its period and mask are unknown.
