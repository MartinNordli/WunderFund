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

Ask-human items: I-11 (search split leaks through temporal adjacency) and I-7 (is_scored needs the vault mask).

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
- confidence: medium. Reweighting assumes the same conditional relation in vault.
- possible use: covariate shift alone predicts a large vault/search gap, so search gains will not translate 1:1. A search score reweighted to vault's (unit, activity) mix is a cheap closer proxy (the per-row weights come from features only).
- rule status: allowed. It uses vault features only, no labels and no mask.
- transfer risk: the test regime is unknown. The vault is a separate period (I-11).

### I-7: [ask human] What is_scored could select. Train-row subsets with a 1.2-1.5x WP lift exist, but no feature event matches the 9.47% share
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
