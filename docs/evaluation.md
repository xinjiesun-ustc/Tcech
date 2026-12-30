# Evaluating TCECH

Call `tcech.metrics.evaluate(rows, annotations=None, hc_threshold=None, bins=10)` once per dataset, split, model configuration and seed. The JSON-compatible report expresses rates as fractions and information in nats. The following definitions and defaults apply to this implementation.

## Prediction records

Each row describes one target submission. The evaluator matches predictions and annotations by `(learner_id, submission_id)`. Duplicate keys in either input and annotations without a matching prediction raise errors.

| Prediction field | Meaning |
| --- | --- |
| `learner_id`, `submission_id`, `problem_id` | Learner, target submission and target problem |
| `p_pass`, `passed` | Marginal pass probability before the verdict and observed outcome (0 or 1) |
| `prior`, `posterior` | Probability maps over the same candidate IDs before and after the verdict |
| `expected_gain` | Expected entropy reduction given the history and target problem |
| `observed_reduction` | Entropy before the verdict minus entropy after it |

Only annotated predictions require the probability maps and entropy measures. Each map must sum to one within 1e-6. The evaluator normalizes residual rounding errors. Expected gain must lie between zero and the smaller of the pre-update entropy and ln(2), with a tolerance of 1e-5. The evaluator clips small negative values to zero. Observed reduction may be negative and must match the entropy difference within 1e-5.

## Expert annotation schema

Use one JSON object per annotated target. Expert annotations enter evaluation only.

| Field | Type | Meaning |
| --- | --- | --- |
| `learner_id` | Nonempty string | Learner ID from the prediction |
| `submission_id` | Nonempty string | Target submission ID from the prediction |
| `endorsements` | Nonempty array of arrays of strings | One array of hypothesis IDs per assessing expert |

An empty inner array records an assessment with no endorsements. Omit missing assessments. Duplicate IDs from one expert count once. Map equivalent explanations to stable hypothesis IDs and use the same labels across variants. Keep endorsed IDs even when absent from the retrieved candidates. They contribute to ambiguity and receive zero model mass.

## Outcome metrics

| Field | Definition |
| --- | --- |
| `n` | Total number of predictions |
| `auc` | Fraction of pass/fail pairs ranked correctly, with half credit for ties. Null for a single outcome class. |
| `accuracy` | Fraction correct when predicting a pass at `p_pass >= 0.5` |
| `nll` | Mean negative log probability of the observed outcome, with probabilities floored at 1e-15 |
| `brier` | Mean squared error of the pass probability |
| `calibration` | Equal-width bins including each lower edge and the final upper edge. Empty bins have null means. |
| `ece` | Mean absolute gap between predicted and empirical pass rates across bins, weighted by bin size |

## Expert agreement and updates

Without annotations, `expert` is null. Otherwise `expert.n` counts matched cases. Expert metrics use these cases or the subsets defined below.

- `before` and `after` compare candidates with the union of expert endorsements. Rank by decreasing probability, breaking ties by ascending ID. `top1` and `top3` report the fraction of cases with an endorsed candidate in the first one or three ranks. `mass` averages the total probability of distinct endorsed IDs. `top3_minus_top1` is the coverage difference. `rescue` is the fraction of Top-1 misses covered at Top-3, or null when there are no misses.
- `paired` reports counts and rates of improvement, no change and deterioration. Top-1 agreement is binary, so switching between two endorsed explanations counts as unchanged. Absolute mass changes up to 1e-7 also count as unchanged.
- `hcer` selects annotated cases whose highest pre-update probability reaches `hc_threshold`. The error rate is the fraction of selected cases where no expert endorsed the top explanation. An empty selection gives a null rate. Omitting the threshold leaves all HCER fields null. Set and document the threshold before test evaluation.

## Group comparisons

`ambiguity_groups` uses the expert ambiguity score in Eq. (17). For each endorsed ID, let *w* be the fraction of assessing experts who selected it. Sum −*w* ln(*w*) over these IDs. Multiple endorsements can make the fractions sum to more than one. The calculation uses them without renormalization. Each group reports mean ambiguity and pre-update agreement.

`bootstrap_95` reports the 2.5th and 97.5th percentiles for Top-1, Top-3 and mass from 1,000 resamples of intact cases per group. Cases are sorted by target key before resampling with NumPy's default generator seeded at 42. Case-level resampling ignores dependence between submissions by the same learner.

`gain_quartiles` groups cases independently by expected gain and reports mean expected and observed entropy reductions. A positive mean can include individual entropy increases.

Both groupings use the within-dataset midpoint percentile `(number below + 0.5 × number tied) / n`. Partition the unit interval into thirds for ambiguity and quarters for gain. Exact boundaries belong to the upper group. Ties stay together, so group sizes can differ. Empty groups have null estimates.
