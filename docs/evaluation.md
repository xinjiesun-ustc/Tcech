# Evaluating TCECH

Call `tcech.metrics.evaluate(rows, annotations=None, hc_threshold=None, bins=10)` once per dataset, split, model configuration and seed. The return value is JSON compatible. Rates are fractions and information measures use natural logarithms (nats). The tie rules, tolerances, bootstrap settings and binning below are implementation conventions. They do not establish the settings of any historical run.

## Prediction and annotation records

Each prediction describes one target submission. The evaluator matches records by the pair of strings `(learner_id, submission_id)`. Use the target submission ID for both records. Duplicate keys in either input or an annotation without a matching prediction raise errors.

| Prediction field | Meaning |
| --- | --- |
| `learner_id`, `submission_id`, `problem_id` | Learner, target submission and target problem |
| `p_pass`, `passed` | Marginal probability of passing before the verdict and actual outcome (0 or 1) |
| `prior`, `posterior` | Maps from the same candidate IDs to probabilities just before and just after the target verdict |
| `expected_gain` | Expected entropy reduction given the history and target problem |
| `observed_reduction` | Entropy before the verdict minus entropy after it |

Only annotated predictions require the probability maps and information measures. Each map must sum to one within 1e-6. The evaluator normalizes residual rounding errors. Expected gain must lie between zero and the smaller of the pre-update entropy and ln(2), allowing 1e-5 for roundoff. A tiny negative value is clipped to zero. Observed reduction can be negative and must match the two distributions within 1e-5.

A single illustrative annotation with five independent assessments looks like this.

```json
{"learner_id":"u3","submission_id":"s9","endorsements":[["boundary","implementation"],["boundary"],["implementation"],["boundary"],["boundary"]]}
```

Map semantically equivalent explanations to stable hypothesis IDs before evaluation. Each inner list contains one expert's choices. An empty inner list records an assessment endorsing no explanation. Omit missing assessments. Duplicate IDs from one expert count once. Keep the same labels across model variants, including endorsed IDs missing from a candidate set. Such IDs still affect ambiguity and contribute zero model mass. Expert annotations are for evaluation alone.

## Outcome metrics

The top-level `n` counts all predictions. `auc` scores tied pass/fail pairs as half wins and is null with a single outcome class. `accuracy` predicts a pass at `p_pass >= 0.5`. `nll` floors the observed outcome probability at 1e-15 before taking its negative logarithm. `brier` averages squared errors.

`calibration` partitions pass probabilities into equal-width bins, including each lower edge and the final upper edge. Empty bins have null means. `ece` averages the absolute difference between mean predicted pass probability and empirical pass rate in each bin, weighted by bin size.

## Expert agreement and behavioral updates

`expert` is null without annotations. Otherwise `expert.n` counts matched cases and every expert metric uses this same set or a specified subset of it.

- `before` and `after` compare hypotheses with the union of expert endorsements. Rank by decreasing probability, breaking ties by ascending hypothesis ID. `top1` and `top3` measure whether any endorsed explanation occurs within the first one or three ranks. `mass` averages the summed probability of distinct endorsed IDs. `top3_minus_top1` is the absolute coverage gap. `rescue` is the fraction of Top-1 misses covered at Top-3 and is null when there are no misses.
- `paired` gives counts and rates for improved, unchanged and worsened cases. Top-1 compares binary agreement indicators, so changing from one endorsed explanation to another is unchanged. Changes in mass of at most 1e-7 in magnitude count as unchanged.
- `hcer` uses the pre-update probability of the highest-ranked explanation. Its denominator counts annotated cases at or above `hc_threshold`. Its numerator counts those where no expert endorsed that explanation. The rate is null for an empty selection. All HCER fields are null if the caller omits the threshold. Choose and document a threshold before evaluating the test set.

## Group comparisons

`ambiguity_groups` groups cases by the expert ambiguity score. For each endorsed ID, let w be the fraction of assessing experts who selected it. Equation (17) computes the sum of −w ln(w) over those IDs. Multiple endorsements can make the fractions sum to more than one. The calculation uses them directly. Each group reports pre-update agreement and the mean ambiguity score.

`bootstrap_95` gives percentile intervals for Top-1, Top-3 and mass from 1,000 resamples of intact cases within each group. Cases are sorted by target key before resampling with NumPy's default generator seeded at 42. Intervals use the 2.5th and 97.5th percentiles. Case resampling does not account for dependence between submissions by the same learner.

`gain_quartiles` independently groups cases by expected gain and reports the means of expected and observed entropy reduction. A positive group mean can include individual increases in entropy.

Both groupings use the within-dataset midpoint percentile `(number below + 0.5 × number tied) / n`. Divide the unit interval into three equal widths for ambiguity and four for expected gain. An exact boundary belongs to the upper group. Equal scores stay together, so group sizes may differ and empty groups report null estimates.
