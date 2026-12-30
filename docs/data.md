# Preparing AIZU trajectories

## Project CodeNet conversion

Use an authorized local copy of [IBM Project CodeNet](https://github.com/IBM/Project_CodeNet#metadata). Point `--root` to the extracted directory containing `metadata/` and `data/`. Choose a fresh output path for each language.

```sh
python -m tcech.codenet --root /path/to/Project_CodeNet --language C --output data/aizu_c.jsonl
```

The converter selects `dataset=AIZU` in `metadata/problem_list.csv` and reads the metadata CSV for each selected problem. It counts judged submissions per learner in the chosen language. The inclusion threshold is **more than 100** submissions for `C`, `Java` or `Python`, and **more than 20** for `JavaScript`. Compare the reported cohort counts with the dataset version and selection records for each run.

- `Accepted` maps to 1. Compile errors, wrong answers, time, memory and output limit violations, runtime errors and `WA: Presentation Error` map to 0.
- The converter skips and counts pending judgments, judge outages, system errors and missing IDs. Unknown statuses, malformed IDs and missing source files raise errors. See [the status definitions](../tcech/codenet.py).
- The converter reads `data/<problem_id>/<language>/<submission_id>.<filename_ext>` as UTF-8, replacing invalid bytes. It never executes student code. The problem name supplies the description. Feedback includes the verdict and any available accuracy field.

**Data handling.** The output contains student source code. Keep it private and check data-sharing permissions before sending any records to an external model.

## Submission schema

Store one UTF-8 JSON object per line. All IDs must be nonempty strings without leading or trailing whitespace.

| Field | Type | Constraint |
| --- | --- | --- |
| `learner_id` | String | Groups all submissions by one learner |
| `submission_id` | String | Unique across the dataset |
| `problem_id` | String | Identifies the submitted problem |
| `timestamp` | Integer | Orders submissions within a learner's history |
| `language` | String | `C`, `Java`, `Python` or `JavaScript` |
| `code` | String | Source text of this submission |
| `passed` | Integer | 1 for a pass, 0 for a failure |
| `feedback` | String, optional | Feedback on this submission only |
| `description` | String, optional | Problem information already available to the learner |

Missing optional fields default to empty strings.

## Learner splits

```python
from tcech import data, features

histories = data.load("data/aizu_c.jsonl")
train, test = data.split(histories, test_fraction=0.2, seed=42)
history = features.events(train[0], parser="lexical")
```

`load` groups submissions by learner and sorts by timestamp, breaking ties by submission ID. Use a finer chronological index when the order of tied submissions is known. The loader keeps short histories. Training and test preparation require at least two submissions per learner.

`split` requires at least two learners. A local seeded generator shuffles the sorted learner IDs. The test count rounds the requested fraction up to a whole learner while reserving at least one learner for training. Each learner's entire history stays in one split. Different learners can attempt the same problem across splits. Save split membership to reproduce a partition. Build the hypothesis memory and problem vocabulary from training learners only.

## Observed process features

Each learner's first retained submission is `e1`. Events record the current code, problem, language, verdict, feedback and description. Changes refer to the immediately preceding event, with an empty reference for the first event. The encoder marks problem switches. For a forecast after *t* observations, use only `history[:t]` and the known target problem ID. The next code, verdict and feedback remain unavailable at prediction time.

- `lexical` counts signed changes in case-sensitive tokens, including comparison operators, without parsing.
- `tree_sitter` also counts changes in syntax edges identified by parent, field and child. Install `tree-sitter>=0.25,<0.28` and the matching grammar package (`tree-sitter-c`, `tree-sitter-java`, `tree-sitter-python` or `tree-sitter-javascript`). A missing grammar raises an error. Recoverable parse errors produce `parse:error`.

For each channel, the summary retains up to 12 distinct additions and 12 removals, limits each label to 96 characters and counts omitted labels. Counts can miss reorderings. `features.tokens` includes the change summary, all lexical tokens from the current source and feedback, the language, problem ID and verdict. It excludes learner and submission IDs.
