# Preparing AIZU trajectories

## From Project CodeNet

Use a local, extracted copy of [IBM Project CodeNet](https://github.com/IBM/Project_CodeNet#metadata) that you have permission to process. Supply the directory containing `metadata/` and `data/`. Run one conversion per language and choose a new output path each time.

```sh
python -m tcech.codenet --root /path/to/Project_CodeNet --language C --output data/aizu_c.jsonl
```

The converter selects entries with `dataset=AIZU` in `metadata/problem_list.csv`, reads each problem's metadata CSV, and retains learners with **more than** 100 judged submissions in the selected language (more than 20 for JavaScript). The language names are `C`, `Java`, `Python` and `JavaScript`. It reports counts for the resulting cohort. Compare those counts against your dataset release and selection records before comparing experimental results.

- `Accepted` maps to 1. Compile errors, wrong answers, time, memory and output limit violations, runtime errors and `WA: Presentation Error` map to 0.
- Pending judgments, judge outages, system errors and missing IDs are skipped and counted. Unknown statuses, malformed IDs and missing source files raise an error. The exact status sets are in `tcech/codenet.py`.
- The source path is `data/<problem_id>/<language>/<submission_id>.<filename_ext>`. Files are read as UTF-8 with replacement for invalid bytes. Student code is never executed. The problem name supplies the description. Feedback includes the verdict and any available accuracy field.
- The output contains student code. Keep it private and review any data-sharing restrictions before sending examples to an external model.

## From normalized JSONL

Use one UTF-8 JSON object per submission. This synthetic example illustrates the format.

```json
{"learner_id":"u1","submission_id":"s1","problem_id":"p1","timestamp":1580000000,"language":"Python","code":"print(2)\n","passed":1,"feedback":"Accepted","description":"Print two"}
```

Use nonempty string IDs, globally unique submission IDs, integer timestamps and the integer verdict 0 or 1. Only `feedback` and `description` are optional. Feedback must describe the current submission only. Problem descriptions should use information already available to the learner.

```python
from tcech import data, features

histories = data.load("data/aizu_c.jsonl")
train, test = data.split(histories, test_fraction=0.2, seed=42)
history = features.events(train[0], parser="lexical")
```

`load` keeps short histories and sorts each learner's submissions by timestamp and then by submission ID. For tied timestamps, the ID is a deterministic tie-breaker. Supply a finer chronological index if the actual order is known. `split` shuffles the sorted learner IDs using a local seeded generator and holds out the requested fraction rounded up, retaining at least one training learner. It requires two or more learners. All consecutive attempts on a problem remain together. Different learners can attempt the same problem across splits. Save the selected IDs if you need to reproduce a specific partition. Construct hypothesis memory only from the training learners.

## Observed process features

Event `e1` denotes the first retained submission of one learner. Each event records the current code, problem, verdict and feedback, with changes relative to the immediately preceding event. The first event uses an empty reference. A problem switch is marked explicitly. For prediction after the first *t* events, use only `history[:t]` and the known target problem. The next code, verdict and feedback must remain unavailable until the outcome is observed.

- `lexical` tracks signed changes in case-sensitive token counts, including comparison operators. It performs no parsing.
- `tree_sitter` adds changes in counts of parent, field and child syntax edges using the language-specific grammar. Install `tree-sitter>=0.25` and the corresponding `tree-sitter-c`, `tree-sitter-java`, `tree-sitter-python` or `tree-sitter-javascript` package. A missing grammar raises an error. Recoverable parse errors are marked `parse:error`.

Each summary retains up to 12 distinct additions and 12 removals per channel, truncates individual labels to 96 characters and records the count of omitted labels. These counts approximate structural edits. They cannot distinguish all reorderings. `features.tokens` also includes all lexical tokens from the current source, feedback, language, problem ID and verdict. It excludes learner and submission IDs.
