# Mapping the manuscript to the implementation

A trajectory consists of chronologically ordered submissions from one learner. A sequence of length T produces T−1 supervised forecasts. At step t, only the history through t and the target problem ID are available. The actual outcome enters after the forecast. The next source code and feedback are available only as history for a later step.

| Manuscript | Implementation | Operation |
| --- | --- | --- |
| Section 4.1, Eq. (2) | `features.events`, `encoding.Vectorizer`, `TCECH.encode` | Represent the first event and adjacent changes, then apply masked self-attention. |
| Section 4.2, Eq. (3) | `Agent.build` and `Agent.prefixes` | Build the bank from training histories and retrieve all distinct candidates using each prefix. |
| Eqs. (4)–(6) | `TCECH.encode`, `TCECH.forward`, `belief.forecast` | Combine state compatibility, signed process evidence and temporal log prior. Mask inactive entries before the softmax. |
| Eqs. (7)–(8) | `TCECH.predictor` and `belief.forecast` | Condition the shared head on state, hypothesis and target ID. Marginalize over all active hypotheses in log space. |
| Eqs. (9)–(11) | `Forecast.information_gain` and `belief.display` | Compute binary mutual information and optionally display all sufficiently supported explanations under unresolved ambiguity. |
| Eqs. (12)–(14) | `Forecast.observe` and `belief.carry_prior` | Reweight by the observed likelihood. Preserve mass outside the current candidates before mixing with the base prior. |
| Eqs. (15)–(16) | `TCECH.forward` and `engine.train` | Minimize mean marginal negative log-likelihood over labeled steps within each batch. Gradients pass through temporal prior updates. |
| Eqs. (17)–(19) | `metrics.evaluate` | Compute expert ambiguity, endorsed mass and high-confidence explanation error on matched cases. |

## Probability audit

For each active hypothesis i, write πᵢ for the current weight and pᵢ for its conditional pass probability. The forecast is p = Σᵢ πᵢ pᵢ. For a pass, the updated distribution has entries πᵢ pᵢ / p. For a failure the entries are πᵢ (1−pᵢ) / (1−p). In the JSONL, `prior` is π before observing the target verdict, and `posterior` is its update. The separate temporal prior ρ spans the full memory.

Expected gain is H(p) − Σᵢ πᵢ H(pᵢ), where H on a scalar is binary entropy. Observed reduction subtracts the entropy of the updated hypothesis distribution from that of π. The latter difference can be negative for an individual outcome. All entropies use natural logarithms.

For live display, specify `--high-entropy`, `--low-gain` and `--threshold` together. Only when H(π) reaches the first threshold and expected gain is at most the second does the code return the set of all candidates whose weights reach the third. `--top-k` controls a separate ranked summary. Neither operation prunes the predictor's candidate set.

## Reference choices

The manuscript does not uniquely determine the following engineering choices. Revisit them when comparing to another implementation.

- The development path uses lexical deltas, signed feature hashing with 256 bins and a training-activated rule inventory. To use the components described in the paper, explicitly choose the LLM, both local encoders and language-specific parsing. The newly supplied prompts are in `tcech/prompts`.
- Each submission yields one composite evidence vector. The neural path adds the frozen code embedding and its first difference. Pretrained encoders use masked mean pooling on up to 256 tokens, configurable with `--max-tokens`. This token limit applies to the encoders. CH-Agent does not truncate its chat payload. Encoders run in evaluation mode on the CPU.
- Syntax changes count signed differences of grammar edges. Feedback includes tokenized current messages and a flag for change. The causal Transformer uses two layers, four heads, width 64, sinusoidal positions and dropout 0.1. Unknown target IDs have zero embedding and are flagged by `known_problem=false`.
- For evidence j at time t, this implementation uses αₜⱼ proportional to sigmoid(wᵀvⱼ + b) exp(−δ(t−j)) over j ≤ t, with δ = 0.05. These normalized weights are shared by all hypotheses. The learned reliability, decay, unit definition and uniform initial bank prior are reference choices. The defaults are η = γ = 1, temperature 1, retention λ = 0.8 and numerical stabilizer 10⁻⁸.
- The encoder projects frozen hypothesis vectors to unit length. The predictor has one GELU hidden layer and emits two logits. The cache holds the latest evidence pointer per selected hypothesis at each step. Pointers describe retrieval and are excluded from the score inputs.
- Fixed-epoch AdamW uses learning rate 0.001, weight decay 0.01, gradient norm clipping at 1 and four learners per batch by default. Training uses five epochs and a single seed unless overridden. The last epoch is evaluated. Expert annotations and held-out scores do not tune the parameters. If a development split is needed, reserve separate learners before preparing the training data.
- Full sequences use right padding. Attention and the evidence-weight matrix scale quadratically in sequence length. Memory masks and scores span the bank. Start with a small cohort and reduce the batch size for long histories. There is no automatic truncation or distributed training.

## Interpretation of controls

| Variant | Change | What stays fixed |
| --- | --- | --- |
| `full` | All scoring and update terms active | Selected preprocessing and retrieval mode |
| `no_validation` | Keep the pre-verdict weights and reset to the base prior at each step | Past observed verdicts remain available in the historical encoder |
| `no_process` | Omit the dense process features from the state and the signed evidence term from the scores | Problem IDs, observed verdicts and cached retrieval masks |
| `id_only` | Replace the projected text vectors with learned vectors tied to hypothesis IDs | Candidate identities and masks from the same bank |

The last two comparisons retain effects of the original retrieval procedure. In particular, `id_only` isolates access to embedding content conditional on the bank. It cannot isolate the entire effect of LLM induction. No claim is made that these controls recover the exact settings behind Figure 6.
