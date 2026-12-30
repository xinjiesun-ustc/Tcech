# TCECH model and training

A trajectory contains one learner's submissions in chronological order. A sequence of length *T* yields *T* − 1 supervised forecasts. At step *t*, the model sees the history through *t* and the next problem ID. The verdict updates the hypothesis weights after prediction. The next code and feedback enter the history only for later forecasts.

## Equations and implementation

| Paper | Implementation | Operation |
| --- | --- | --- |
| Section 4.1, Eq. (2) | `features.events`, `encoding.Vectorizer`, `TCECH.encode` | Encode the initial event and successive changes with masked self-attention. |
| Section 4.2, Eq. (3) | `Agent.build`, `Agent.prefixes` | Build the hypothesis bank from training histories and retrieve all distinct candidates for each prefix. |
| Eqs. (4)–(6) | `TCECH.encode`, `TCECH.forward`, `belief.forecast` | Combine state compatibility, signed process evidence and the log temporal prior. Mask inactive entries before softmax. |
| Eqs. (7)–(8) | `TCECH.predictor`, `belief.forecast` | Condition the shared head on state, hypothesis and target ID. Marginalize over active hypotheses in log space. |
| Eqs. (9)–(11) | `Forecast.information_gain`, `belief.display` | Compute binary mutual information and apply optional display thresholds. |
| Eqs. (12)–(14) | `Forecast.observe`, `belief.carry_prior` | Reweight candidates by the observed likelihood. Preserve mass outside the candidate set before mixing with the base prior. |
| Eqs. (15)–(16) | `TCECH.forward`, `engine.train` | Minimize mean marginal negative log-likelihood over labeled steps in each batch. Gradients propagate through temporal updates. |
| Eqs. (17)–(19) | `metrics.evaluate` | Compute expert ambiguity, endorsed mass and high-confidence explanation error on matched cases. |

## Forecast and update

For active hypothesis *i*, let πᵢ denote its current weight and pᵢ its conditional pass probability. The marginal pass probability is p = Σᵢ πᵢ pᵢ. After a pass, the updated weight is πᵢ pᵢ / p. After a failure, it is πᵢ (1−pᵢ) / (1−p). The JSONL fields `prior` and `posterior` give the candidate weights before and after the verdict. The temporal prior ρ spans the full bank.

Expected gain is H(p) − Σᵢ πᵢ H(pᵢ), where H of a scalar denotes binary entropy. Observed reduction is the entropy of `prior` minus that of `posterior` and can be negative for an individual outcome. All entropies use natural logarithms.

For live display, set `--high-entropy`, `--low-gain` and `--threshold` together. When H(π) reaches the first cutoff and expected gain is at most the second, `retained` lists all candidates whose weights reach the third. Otherwise it is null. `--top-k` controls a separate ranked summary. Display settings leave the forecast unchanged.

## Implementation defaults

These settings describe the released code. The paper leaves some choices open, including evidence units, reliability weighting, decay and the initial prior.

- **Input features.** The default uses lexical changes, signed feature hashing with 256 bins and rules activated by training data. For the LLM configuration, select `--agent llm`, `--parser tree_sitter`, `--code-model` and `--text-model`. See [CH-Agent](agent.md) for the prompt templates and retrieval settings.
- **Evidence.** Each submission contributes one vector. Syntax features count signed changes in grammar edges. Feedback features include current message tokens and a change flag. A local code encoder adds its frozen embedding and the difference from the previous embedding.
- **Frozen encoders.** Both use masked mean pooling on up to 256 tokens (`--max-tokens`) and run on the CPU in evaluation mode. This limit applies only to encoders. CH-Agent sends full histories.
- **State and prediction.** The causal Transformer uses two layers, four heads, width 64, sinusoidal positions and dropout 0.1. Unknown target IDs have zero embeddings and `known_problem=false`. The model projects frozen hypothesis vectors and normalizes them to unit length. The prediction head has one GELU hidden layer and two output logits.
- **Weighting.** For j ≤ t, αₜⱼ is proportional to sigmoid(wᵀvⱼ + b) exp(−δ(t−j)), with δ = 0.05. All hypotheses share these normalized weights. The base prior is uniform. Defaults are η = γ = 1, temperature 1, retention λ = 0.8 and numerical stabilizer 10⁻⁸. The cache stores the latest evidence pointer per candidate and step for inspection. Pointers do not enter the scores.
- **Training.** AdamW uses a learning rate of 0.001, weight decay 0.01, gradient norm clipping at 1 and four learners per batch. The default run uses five epochs and one seed. Evaluation uses the final epoch. Expert annotations and held-out scores play no role in tuning. Reserve separate learners before data preparation if a development split is needed.
- **Sequence length.** Batches use right padding. Attention and evidence weights scale quadratically with sequence length. Masks and scores span the bank. Use a small initial cohort and reduce batch size for long histories. Training supports neither automatic history truncation nor distributed execution.

## Ablations

| Variant | Change | What stays fixed |
| --- | --- | --- |
| `full` | All scoring and update terms active | Selected preprocessing and retrieval mode |
| `no_validation` | Keep pre-verdict weights and use the base prior at every step | The history encoder still sees past verdicts |
| `no_process` | Remove dense process features from the state and signed evidence from the scores | Problem IDs, observed verdicts and cached retrieval masks |
| `id_only` | Replace projected text vectors with learned hypothesis ID vectors | Candidate identities and masks from the same bank |

Both `no_process` and `id_only` retain the effects of retrieval. With a fixed bank, `id_only` measures the contribution of text embeddings conditional on that bank. It cannot isolate the full effect of LLM induction. The exact settings used for Figure 6 remain unverified.
