# TCECH

**From Semantic Plausibility to Behavioral Evidence: Treating Cognitive Explanations as Competing Hypotheses for Learner Modeling in Programming Education**

[中文使用说明](README.zh-CN.md) · [Model and assumptions](docs/model.md) · [Data](docs/data.md) · [CH-Agent and prompts](docs/agent.md) · [Evaluation](docs/evaluation.md)

This PyTorch reference implementation was written from the revised manuscript. It estimates a distribution over competing explanations, predicts a binary outcome for a known target problem, and then uses the observed outcome to update the explanations. It includes a training pipeline, independent numerical checks and tests.

**Provenance.** The original training repository, checkpoints, exact prompts, split files and expert annotations were unavailable for this implementation. The prompts here are new. Code-level choices and configurable defaults are documented in [docs/model.md](docs/model.md). The examples exercise the software. No run here establishes the paper's four-dataset scores.

## Quick start

Use Python 3.10+ in the repository root. The minimal installation supports a network-free example, with a rule-based agent and hashed features.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m tcech demo --out runs/demo
python -m tcech cases
python -m unittest discover -s tests -v
```

Choose fresh output directories for each run. The demo creates eight synthetic learner histories, fits on six and holds out two. It saves a checkpoint, prediction JSONL and metrics. Replay one forecast without a target verdict:

```sh
python -m tcech predict --checkpoint runs/demo/run/seed-42/model.pt \
  --history runs/demo/history.jsonl --problem format
```

`cases` recalculates Figure 7 using the four displayed groups and rounded numbers. The resulting leaders are h2 (0.581) and h3 (0.540). This calculation uses no model checkpoint. The separate [source edit checker](scripts/check_edits.py) accepts a local archive with the two submission windows and a manifest. It verifies the edits and verdicts independently. No source archive is distributed here.

## Prepare a dataset

Install optional parsers, frozen local encoder support and plotting tools as needed. See [data preparation](docs/data.md) for the JSONL schema, language filters and split details.

```sh
python -m pip install -e '.[ast,encoders,plots]'
python -m tcech.codenet --root /path/to/Project_CodeNet --language C --output data/c.jsonl
python -m tcech prepare --data data/c.jsonl --out cache/c \
  --parser tree_sitter --test-fraction 0.2 --split-seed 42
```

Run each language separately. For an existing split, use `--data train.jsonl --test-data test.jsonl`. Learners and submissions must be disjoint. Every retained trajectory needs at least two events. The memory and problem vocabulary come from training learners only. The manifest records membership, number of forecast steps, memory entries and the encoding configuration. Each seed can reuse the same candidate masks. Use `--sample-test N` only for a prespecified subset analysis. The paper describes 50 JavaScript test learners and 100 for each other language in the GPT-4o comparison. The original sample IDs are unknown.

### LLM retrieval and local encoders

**Opt in only with approved data.** The LLM path sends observed code and feedback to a chat-completions endpoint. It can incur substantial fees. Review the [payload, environment variables and limits](docs/agent.md) and inspect the [induction](tcech/prompts/induce.txt), [canonicalization](tcech/prompts/canonicalize.txt) and [retrieval](tcech/prompts/retrieve.txt) templates first.

```sh
python -m tcech prepare --data data/c.jsonl --out cache/c-llm \
  --parser tree_sitter --agent llm --llm gpt-4o-mini \
  --code-model /path/to/code-encoder --text-model /path/to/text-encoder
```

Supply credentials through the environment. Both local encoder directories must contain a tokenizer, model configuration and compatible encoder weights in safetensors format. Neither encoder is downloaded. For live use with this configuration supply the same `--code-model` directory and explicitly pass `--allow-llm`. The checkpoint includes the frozen hypothesis embeddings. Each live call replays prefix retrieval, so historical LLM candidate sets may vary. For controlled comparisons reuse the prepared cache.

## Train and evaluate

```sh
python -m tcech train --cache cache/c --out runs/c --device cpu \
  --epochs 5 --batch-size 4 --seeds 42,43,44,45,46
python -m tcech evaluate --predictions runs/c/seed-42/predictions.jsonl \
  --annotations data/c_annotations.jsonl --output runs/c/expert.json
python scripts/plot_results.py --metrics runs/c/expert.json --out runs/c/plots --label AIZU_C
```

Use the actual cache path for the chosen preparation mode. The five example seeds and training budget are configurable. Add `--device cuda` on a supported GPU in place of `--device cpu`. Use `python -m tcech train --help` to inspect controls. To evaluate only outcome metrics, omit `--annotations`. To compute Eq. (19), also supply a predetermined `--hc-threshold`. A missing threshold yields a null rate. See [evaluation](docs/evaluation.md) for conventions and the annotation format. Free-text endorsements must be mapped to the memory's IDs before evaluation.

| Artifact | Contents |
| --- | --- |
| `cache/c/manifest.json` | Frozen memory, problem IDs, preprocessing settings and split membership |
| `runs/c/config.json` | Training settings and seeds |
| `runs/c/seed-42/model.pt` | Inference weights, encoder metadata and memory |
| `runs/c/seed-42/train.json` | Mean training loss by epoch |
| `runs/c/seed-42/predictions.jsonl` | One row per target, including both distributions, likelihoods and evidence references |
| `runs/c/seed-42/metrics.json` | Outcome and optional expert metrics |
| `runs/c/summary.json` | Mean and sample standard deviation for defined outcome scores across seeds |

Ablation switches are `--variant no_validation`, `--variant no_process` and `--variant id_only`. Run each with the same cache and seed list in a separate output directory. Their precise scope and limits are in [docs/model.md](docs/model.md).

**Data handling.** Source files, caches, expert records and predictions may contain sensitive information. Keep them local. The inference code loads PyTorch tensor checkpoints with `weights_only=True`. Use trusted input files. The implementation never executes submitted programs.
