# Review: cons-gm1-2 (gm-1 variant B, wmse + 0.1 * (1 - pooled batch weighted Pearson))

Reviewer verdict: **accept_with_caveat**. The run is valid and significant vs the mse parent, but its extra
component (the pooled Pearson term) is unmeasurable against its sibling cons-gm1-1. Within noise, prefer
cons-gm1-1, which is simpler and has no extra code. Lessons: L-6 (new), L-5, L-4.

Parent: baseline-gru-v2-s2 (7dfb353). Run: f7b3921, wt/cons-gm1-2. Sibling (the ablation): cons-gm1-1, same seed.

## Audit checklist
| Check | Finding |
|---|---|
| Idea match | Pass. Config = cons-gm1-1 + `pearson_lambda: 0.1`, `pearson_min_seqs: 16`. The diff (7dfb353..f7b3921) is src/train.py +25 lines and tests/test_pooled_wpearson.py, plus the config. The term is lambda * (1 - rho_w) with rho_w pooled over all masked rows of the batch's sequences, as gm-1 specifies. The keys default to off, so other configs are unaffected. |
| Correctness of pooled_wpearson | Pass. w = mask * \|clip y\|. It uses weighted means, cov / sqrt(var_y * var_p), per target and then the mean over t0/t1. y and pred are clipped like the scorer, and it runs in float64. This is algebraically the same as weighted_pearson_np / the metric on pooled rows. The test asserts abs diff < 1e-5 against the numpy monitor, a finite gradient and zero gradient on warm-up rows. Clamping pred zeroes the gradient outside [-2, 2], which matches the metric and is harmless (I-2: clipping hardly binds). The batch has 32 sequences, above the 16-seq guard, so the term applies to every step except the final 1-seq batch per epoch. The writeup documents this. A batch rho is a biased estimator of the population rho, which is acceptable for an auxiliary term. |
| Future information / causality | Pass. The model is unchanged. The loss term uses labels only during training and is pooled within the training batch. |
| Fitting outside train / seq identity | Pass. Train rows only. No seq_ix. |
| Label access | Pass. The diff has no secure-dir, eval/, data/splits/, search_y or vault_y references. The logs show only the eval/run_solution.py runtime self-check on search features. |
| Scorer and constraints | Pass. constraints_ok true, parity 1.7e-5, 32.6 us/row, runtime 1286 s, artifact 0.68 MB. solution.py is identical to the parent's. The self-check is deterministic. |
| Significance | vs parent s2: +0.0188, gain_norm 16.5, CI [+0.0130, +0.0247], significant. vs sibling cons-gm1-1: +0.0004 search (0.34 noise_std), +0.0003 masked, internal val +0.0004. Per unit within +-0.0015. No sibling paired CI was computed, but the gap is far inside noise. |

## Ablation
cons-gm1-1 is the ablation of the pooled term: same seed, same wmse and same trunk, and the only difference is
the term. The term's measured effect is about 0. All of this run's gain over the parent is the wmse gain (L-5).

## Why the term does nothing
At lambda 0.1 the term is about 4% of the loss (0.1 * 0.55 vs wmse about 1.4). Also, wmse already targets the
population optimum of the same metric (I-1), so the term's gradient adds little new direction. In-sample
train_batch_rho ends at 0.448, close to the internal val of 0.4265.

## Recommendation
- Do not carry pearson_lambda 0.1 forward.
- If gm-1's lambda 0.5 arm is run, it needs about 2x 0.003 paired sd (L-4) to be detectable. Run it against
  cons-gm1-1, not the mse parent.
- pooled_wpearson is tested and reusable.
