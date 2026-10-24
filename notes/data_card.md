# Data card: Wunder Fund Alpha Connectome

Written by explorer, 2026-10-25. Every number comes from a script in `scripts/explore/`. Raw outputs are in
`runs/explore/*.json`, and the key numbers are in `notes/data_profile.json`. Rerun a script with
`bin/launch explore none train python scripts/explore/<script>.py`. Labels exist only for the train split
(9546 sequences). Search and vault were analysed through their features only.

## Schema
- Each sequence has 20,000 steps with 112 float32 features in meta.json order (never sort them). Steps 0-98 are warm-up and steps 99-19,999 are required (19,901 per sequence). The targets t0 and t1 are float32 (meta.json).
- No feature in train, search or vault is NaN or inf (meta.json `nonfinite_feature_counts`).
- Every feature is already transformed to a normal-like scale. Most values lie in about [-2.33, 2.33], the 1%/99% normal quantiles. The special values -5.1993 and +5.1993 equal norm.ppf(1e-7), the clip bound of an sklearn-style QuantileTransformer. -5.1993 makes up 12.8% of a5, 12.4% of a6 and 35.8% of a7. It is rare elsewhere, though it does occur in i0_dv0/1/3 (02_features.py). Treat these values as a "missing or at-minimum" flag, not as a magnitude.

## Sizes
- train 9546 / search 1061 / vault 1873 sequences. The test set has 1970 sequences (39.4M rows).
- Vault: 3,528,273 of 37,274,573 required rows are is_scored (9.47%). This was measured by the frozen code.

## Targets (01_targets.py, 01b_target_units.py, 05_decompose.py)
- **t0**: mean -0.271, std 1.003, skew +1.17, excess kurtosis 11.4, min -60.4, max 30.5. Quantiles: q01 -1.97, q25 -0.66, q50 -0.47, q75 0, q99 3.14. **t1** is nearly identical: mean -0.266, std 1.006, skew +1.26.
- 3.14% of t0 rows (3.18% of t1) have |t| > 2. Those clipped rows carry 9.0% of the total metric weight. Rows with |t| >= 1 are 23.6% of rows and carry 56.6% of the weight.
- **21.9% of t0 values are exactly 0** (t1 21.8%). The zero share varies by sequence: median 22%, 5-95% range 4.5%-39%.
- **Targets are discrete**: t = u x k, where k is an integer and u is a per-sequence unit. All 9546 train sequences use one of exactly 4 units: 0.65687 (4078 seqs), 0.46854 (3151), 0.12543 (1182) and 0.24133 (1135). Within each unit group the std of t is about 1.0 (0.983-0.998), so u is a tick divided by that group's k standard deviation. The group means differ: -0.384, -0.276, -0.034 and -0.099 for the units in the order listed.
- The **t0/t1 relation**: Pearson -0.726. Using t0 as a prediction of t1 scores WP -0.858. In unit terms, k0+k1 is -1 in 46.7% of rows, -2 in 29.5%, -3 in 5.2%, 0 in 4.1% and > 0 in 9.1%. The most common (k0, k1) pairs are (0,-1) 19.7%, (-1,0) 19.6% and (-1,-1) 10.7%. Write c = (t0+t1)/2 for the common part, which is negative in 86.6% of rows and looks like a spread or crossing cost, and d = (t0-t1)/2 for the direction part. c carries 13.9% of var(t0) and d carries 86.9%, with corr(c, d) = -0.011.
  - An oracle that knows only c scores **WP 0.426** on t0 (0.424 on t1). An oracle that knows only d scores 0.968. A predictor that gets the cost part exactly right already matches the GRU's search score of 0.417.
  - From the current row alone, LightGBM predicts c at Pearson 0.540 but d at only 0.223 (240 seqs, 05_decompose.py).
- **Autocorrelation** of t0, pooled: lag 1 0.976, lag 10 0.893, lag 50 0.675, lag 100 0.508, lag 200 0.335, lag 500 0.159, lag 1000 0.084, lag 5000 0.028. After removing per-sequence means: lag 100 0.482, lag 1000 0.035, lag 5000 -0.025. t1 is the same within 0.005. The decay is not linear, so the target is not a fixed-H forward return in step time. It fits a smoothed, roughly exponentially weighted forward move, or a fixed horizon in event time, with an e-folding of about 100-150 steps. t0 changes on 7.6% of steps (median run length 17 steps, 5-95% range 5-68).
- The cross-correlation t0[s] vs t1[s+lag] is symmetric and peaks at lag 0, so both targets share the same horizon and alignment.
- **Step dependence**: none. The std of t0 per 2000-step block ranges from 0.988 to 1.021 and the mean from -0.264 to -0.277. At step 19,999 the std is still 0.987 and the zero share 0.218, so the target is not truncated at the end of a sequence. Its horizon reaches beyond the sequence window.
- Per-sequence means explain 5.0% of t0 variance. The per-sequence std ranges 0.55-1.40 (5-95%).

## Features (00_peek.py, 02_features.py, 05b_spread_columns.py)
- **Price-like p columns are relative, not levels.** The variogram of the i0 bid group, normalised by 2 x variance, is 0.16 at lag 1, 0.60 at lag 100, 0.75 at lag 1000 and 0.78 at lag 15000. It flattens out instead of growing with the lag as a random-walk level would.
  - 48.3% of rows have an i0 price vector exactly equal to the i1 price vector (per sequence: median 49%, range 0-91%). This only happens if both books are encoded relative to their own reference.
  - The values come from a shared, symmetric codebook. 64% of the distinct price values also appear with the opposite sign.
- **All 11 bid columns change together** on every bid change (fraction 1.000). This happens on 20.5% of steps for i0 and 9.7% for i1. When the bid changes, the ask changes too in 97.9% of cases, and the dp group (trade price) in 97.3%. Each sequence contains a median of 22 distinct values per i0 price column.
- **No single column behaves like the best bid/ask.** Mapping any single i0 price column's exact value to k0+k1 gives about the same out-of-sample R², 0.087-0.124 for every p column. The dp columns are the most informative at 0.18-0.19. Every column identifies the same joint book state.
  - The columns carry mixed signs. The first PC of bid-side changes (61% of variance) loads with the opposite sign on p4, p5 and p10. Within-sequence correlations with k0+k1 are positive for p0-3, p6-9, p11, p12, p14, p15, p18 and p21, and negative for p4, p5, p10, p13, p16, p17, p19 and p20.
  - In LightGBM gain for c, i0_p3 (14%) and i0_p14 (9%) rank top. "Closest to mid" cannot be established from the transformed values.
- **Tick discreteness**: price columns take a few dozen values per sequence, and 55,761 distinct values across the sampled price and dp columns. Values do not sit on a simple normal-quantile grid k/N: at most 16% of values are on any grid tested (N = 99-1000). The spread in ticks is visible only through the targets, where k0+k1 is -1 or -2 in 76% of rows.
- Volume columns (v) are near-continuous: about 11k distinct values per sequence for i0, which changes on 66-68% of steps.
- **a0-a7**:
  - None is constant within a sequence. Per-sequence means explain 0-28% of their variance.
  - None is time-like: |corr with step| <= 0.03.
  - a1 and a4 are white-noise-like, with variogram 1.44 and 0.59 at lag 1.
  - a2 and a3 are slow, smooth series, with variogram 0.0075 and 0.001 at lag 1 and 0.49 and 0.25 at lag 100. They are EMA-like regime or volatility indicators.
  - a0 changes on 99.4% of steps, a5 and a6 on 92-94%. a5 and a6 hold the -5.1993 sentinel in about 12.5% of rows.
  - a7 has only 152 distinct values, changes on 64% of steps, is the sentinel in 35.8% of rows, and changes together with i0 prices in 78% of price changes. It is count- or regime-like.
- Strongest single correlations with t0 (within-sequence demeaned): i0_p3 +0.170, i0_p0 +0.166, i0_p7 +0.165, i0_p10 -0.163. These are all common-part (cost) signals.
- The per-sequence std of t0 correlates with the per-sequence std of i0_dv0-3 (+0.34) and the mean of a5 (-0.40).

## Can targets be reconstructed from future features? (03_reconstruct.py, 03b_reconstruct_nonlinear.py)
This tests the data, not a model feature. Fit on 160 train sequences, evaluated on 80 others.
- A linear regression of t0 on x[s+h] - x[s] (all 112 features) peaks at Pearson 0.227 (h = 300-500). That is *below* a linear causal model on past differences (0.307, WP 0.359). Current plus future levels reach 0.328 at best (h = 500).
- LightGBM on the current row plus future differences predicts direction d at Pearson 0.231 with no future information, 0.318 at h = 10, **0.370 at h = 50**, 0.356 at h = 200 and 0.301 at h = 800. t0 WP goes from 0.349 to 0.474 (best at h = 50-200).
- Conclusion: no transformation found reconstructs the targets from the features. Future features add +0.14 Pearson on d at best, and the gain peaks at h ≈ 50-200 steps, consistent with the ACF horizon. The anonymised book encodes book shape relative to a reference, not the mid-price path. The direction part therefore has to be inferred from order flow (volumes, trades, a-features), while the cost part c comes from the book shape.

## Temporal structure
- There is no drift with step: target moments are flat across blocks, and no feature has |corr(step)| > 0.07.
- Time advances in events, not wall-clock time. Some sequences have i0 prices changing on 0.5% of steps (one t0 value held for more than 1000 steps), others on 28%.

## Train-vs-valid shift (04_adversarial.py, 05_decompose.py, 07_baseline_preds.py)
Summary features per sequence: mean, std and change rate of each of the 112 columns, plus the sentinel share of a-columns (344 features). LightGBM, 5-fold OOF, 500 sequence bootstraps.
- **Train vs vault AUC 0.990 (95% CI 0.988-0.992)**, n = 1873 vs 1873. The null check train vs search gives 0.474 (0.450-0.498). Search vs vault gives 0.988 (0.984-0.991).
- 73% of summary features have |standardised mean difference| > 0.1. The largest are mean i1_v18 -0.73, mean i1_v13 -0.64, std a6 +0.56, std a2 -0.54, mean i0_p3 +0.54, and the i0 price change rate +0.49. The vault book updates more often.
- 88.6% of vault sequences get an OOF probability > 0.8, against 2.9% of train sequences.
- The unit group is identifiable from per-sequence summaries with **CV accuracy 0.9995**. The predicted vault unit mix is 0.125/0.241/0.469/0.657 = 21%/19%/23%/37%, against 13%/12%/32%/43% in train. The search prediction matches train: 12%/11%/32%/45%. The vault therefore has more of the low-|mean| unit groups.
- The baseline GRU's predictions agree: mean p0 is -0.237 on vault vs -0.295 on search, and the median per-sequence mean is -0.24 vs -0.34.

## Metric behaviour
- Weights are |clip(y)|. Zero targets (22% of rows) carry no weight. Rows with |y| >= 1 carry 57% of the weight, and clipped rows carry 9%.
- Pooling is global, so per-sequence level and scale matter. The common part c varies with the unit group (group mean of t0 from -0.38 to -0.03). This alone is worth WP 0.43 as an oracle. Getting each sequence's level right (unit group, spread regime) is worth a lot of score.
- Predictions above |2| are clipped. GRU predictions exceed |2| on fewer than 0.001% of rows, so clipping is irrelevant for it.
- The top 10% of sequences by weight carry 14.0% of the t0 weight (06_noise.py), so the weight is not concentrated in a few sequences.
- The masked vault score (0.617) is far above the all-rows search score (0.417). The mask (9.5% of rows) probably favours rows with predictable cost or large |t|, but this cannot be tested without the mask (sealed). It is an open question for anomaly-hunter.

## Inference constraints
- 1 vCPU, 16 GB, 60 min for 39.4M rows, which is 91.4 us/row total. The project's 75% budget is 2700 s, or 68.5 us/row.
- The official baseline costs 33.8 us/row, a projected 1332 s, leaving about 35 us/row of headroom.
- ZIP <= 20 MB. Packages: numpy/onnxruntime/pyarrow plus the starter requirements. Predictions must be deterministic and causal, and the state resets on each new seq_ix.

## Split recommendation
- **Keep split_v1** (search = 1061 random train sequences, vault = official valid). The vault is the only labelled data from the shifted regime (AUC 0.99), and it must stay sealed for final selection.
- Search does **not** mirror the vault or test (search vs vault AUC 0.988). Search scores will track train-like conditions. Add two cheap diagnostics, without a new split file:
  1. Report search scores per unit group as well (the unit is computable from the search labels inside the scorer).
  2. Report a search score reweighted to the vault's predicted unit mix (21/19/23/37%).
- If search and vault rankings disagree at final selection, prefer candidates that are robust across unit groups.

## Noise estimate and mode recommendation (06_noise.py; GRU numbers from runs/baseline-gru-s*/score.json)
- Reference: a ridge on [x, x-x[-10], x-x[-99]] fit on 300 sequences from the other folds.
  - Fold scores on ~1909 sequences each: 0.326, 0.330, 0.327, 0.334, 0.325 (mean 0.328, std 0.0035).
  - Sequence-bootstrap **SE of the score at 1061 sequences: 0.0080**. The SE is 0.0060 at 1910 and 0.0023 for all 9546 pooled.
  - The **paired** SE of a difference between two related predictors (ridge vs current-row ridge) is **0.0013** at 1061.
- GRU baseline: search scores 0.41658, 0.41719 and 0.41658 over 3 seeds (seed std 0.00035). The bootstrap SE is 0.0058.
- **Recommend holdout mode.** Model selection compares candidates on identical sequences, and the paired SE (about 0.0013) resolves gains of about 0.003. CV mode would cut the absolute SE about 2x but cost 5x training, while absolute-level noise does not drive selection.
- The seed std (0.00035) is 4x smaller than the paired bootstrap SE. The protocol's "gain > 2 x noise_std" gate would be too permissive with noise_std = seed std. Make the paired-bootstrap 95% CI the binding test, or set noise_std = max(seed std, paired SE) ≈ 0.0013.

## Open questions
1. What does is_scored select? The masked vault score is 0.617 and the all-rows search score 0.417. (anomaly-hunter; the mask is sealed, so the work goes through the scorer.)
2. Exact target definition. A cost-plus-direction structure fits all the measurements: k0+k1 <= 0 in 91% of rows, both targets right-skewed, horizon about 100 steps. One candidate is t0 = long-side move net of the spread and t1 = short-side move net of the spread. The cost part alone is worth WP 0.43.
3. Is the test set closer to the vault's regime or to train's? With vault AUC 0.99, retraining on train+valid for the final submission is likely to matter.
4. The price encoding: a shared quantile codebook with per-column sign flips. Can it be inverted to ticks relative to mid, which would give a usable spread feature?
