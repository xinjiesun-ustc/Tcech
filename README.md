# TCECH

[中文说明](README.zh-CN.md) · [Model](docs/model.md) · [Data](docs/data.md) · [CH-Agent](docs/agent.md) · [Evaluation](docs/evaluation.md)

**From Semantic Plausibility to Behavioral Evidence: Treating Cognitive Explanations as Competing Hypotheses for Learner Modeling in Programming Education**

TCECH estimates how likely a learner is to pass the next programming submission. Given the submission history and the next problem ID, it assigns weights to competing explanations and predicts a pass probability under each one. Once the verdict arrives, the model updates the weights using the likelihood of that outcome.

This PyTorch implementation follows the method described in the paper. The prompt templates and defaults are specific to this release. The original training code, exact prompts, data splits, checkpoints, prediction logs and expert annotations are unavailable here. Reproducing the reported scores requires the corresponding experimental records.

## Install

Use Python 3.10 or later. Run the commands from the repository root. Each run needs a new or empty output directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Run the training demo

```sh
python -m tcech demo --out runs/demo
python -m tcech predict --checkpoint runs/demo/run/seed-42/model.pt \
  --history runs/demo/history.jsonl --problem format
```

The offline demo generates eight synthetic learner histories. It trains a small model on six histories for two epochs, evaluates it on the other two, then reloads the checkpoint for a single forecast. It uses rule-based retrieval and hashed features. The demo predictions and reports carry `includes_synthetic_demo: true` and the plotting script labels the figures accordingly. These scores measure performance on the example histories only.

## Train on Project CodeNet

Prepare one language at a time using a local copy of [Project CodeNet](https://github.com/IBM/Project_CodeNet). The converter selects AIZU submissions for C, Java, Python or JavaScript. If you already have [normalized JSONL](docs/data.md), skip conversion.

```sh
python -m pip install -e '.[ast,encoders,plots]'
python -m tcech.codenet --root /path/to/Project_CodeNet --language C \
  --output data/aizu_c.jsonl
```

Each history needs at least two submissions. By default, preparation holds out 20% of learners, rounded up. To reuse a split, replace `--data data/aizu_c.jsonl` with `--data train.jsonl --test-data test.jsonl`. Learner and submission IDs must be disjoint across the two files. Only training histories contribute to the hypothesis memory and problem vocabulary.

### LLM retrieval and local encoders

The paper uses a frozen language model for hypothesis induction, canonicalization and retrieval. The following commands select this backend explicitly. Configure the endpoint and credentials as described in [CH-Agent](docs/agent.md). The local encoder directories must include the tokenizer, configuration and safetensors weights.

**Data handling.** This mode sends source code, feedback and task information to the configured endpoint. Check data permissions and API costs first. Keep credentials, submissions, caches, checkpoints and predictions private.

```sh
python -m tcech prepare --data data/aizu_c.jsonl --out cache/c-llm \
  --parser tree_sitter --agent llm --llm gpt-4o-mini \
  --code-model /path/to/code-encoder --text-model /path/to/text-encoder
python -m tcech train --cache cache/c-llm --out runs/c-llm \
  --epochs 5 --batch-size 4 --seeds 42,43,44,45,46
```

### Offline retrieval

The offline backend builds its memory from predefined rules and uses feature hashing by default. It makes no API calls. Report this configuration separately from LLM runs.

```sh
python -m tcech prepare --data data/aizu_c.jsonl --out cache/c-offline \
  --parser tree_sitter --agent offline
python -m tcech train --cache cache/c-offline --out runs/c-offline \
  --epochs 5 --batch-size 4 --seeds 42,43,44,45,46
```

The seeds and training budget above are examples. To compare `full`, `no_validation`, `no_process` and `id_only`, pass `--variant` to `train` and use separate output directories with the same cache and seeds. See the [model settings and ablations](docs/model.md). Use `--sample-test N` only for a designated subset analysis and record the selected IDs.

## Evaluate a run

Each seed directory contains `model.pt`, `train.json`, `predictions.jsonl` and `metrics.json`. The run directory contains `config.json` and `summary.json`. The summary records the mean and sample standard deviation of each defined outcome metric across seeds.

```sh
python -m tcech evaluate --predictions runs/c-llm/seed-42/predictions.jsonl
python scripts/plot_results.py --metrics runs/c-llm/seed-42/metrics.json \
  --out runs/c-llm/plots --label AIZU_C
```

Expert agreement requires a separate [annotation file](docs/evaluation.md) aligned to the hypothesis IDs in the run. The evaluator returns `expert: null` without annotations. For Eq. (19), specify a confidence threshold fixed before evaluation using `--hc-threshold`.

```sh
python -m tcech evaluate --predictions runs/c-llm/seed-42/predictions.jsonl \
  --annotations data/c_annotations.jsonl --output runs/c-llm/expert.json
```

For a live forecast, supply one learner's completed history and the target problem ID. A checkpoint trained with the LLM configuration above also requires `--allow-llm` and the same `--code-model` directory. Live requests repeat retrieval. Reuse the prepared cache for comparisons with fixed candidates.

## Check the numerical examples

`python -m tcech cases` recomputes the Bayesian updates from the rounded probabilities in Figure 7. It treats “Others” as one group and uses the pass verdict in both examples. The four-group entropy calculations run independently of model inference.

[check_edits.py](scripts/check_edits.py) checks code edits and verdicts against a separately supplied archive containing six submissions and `submissions.csv`. Linking those edits to model probabilities requires the original prediction logs.
