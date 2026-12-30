# CH-Agent

This reference implementation follows the roles described in Section 4.2. The three prompt templates and the lightweight offline rules were written for this code release. The original experiment's exact prompts, model snapshots, memory contents and retrieval logs were unavailable.

## What reaches the predictor

1. Split by learner **before** calling `build`. Pass one chronological trajectory per training learner. Freeze and reuse the resulting memory for every split of a run. If an input event has a `split` field, induction accepts only `train`. The caller is responsible for the partition when role labels are absent.
2. At step t, call `retrieve` with the learner's observed prefix through t. The known next problem ID is a separate predictor input. Keep all fields of the unobserved submission out of the retrieval request.
3. The returned dictionary maps each canonical hypothesis ID to its historical event IDs. Repeated entries are merged. The API returns all distinct candidates in memory order. Evidence IDs allow trace inspection. Model scores use the observed events, and LLM confidence is discarded.
4. Keep the memory tied to its run. IDs assigned to LLM outputs depend on the canonical descriptions. When comparing two independently built memories, align any expert labels to the correct IDs first.

For example, given lists of normalized submissions from a learner-disjoint split:

```python
from tcech.agent import Agent
from tcech.features import events

agent = Agent()
memory = agent.build([events(rows) for rows in train_trajectories])
observed = events(test_trajectories[0][:1])
candidates = agent.retrieve(observed, memory)
```

To evaluate every prefix, iterate over `agent.prefixes(history, memory)`. It yields one independent candidate mapping per observed event. The offline backend scans each code submission once and keeps separate evidence lists for each problem. Consume snapshots as they arrive to avoid storing repeated evidence lists. The LLM backend sends one prefix at a time, only as requested.

## Backends

**Offline** is the network-free default for development and tests. Training events activate an explicit set of reusable English descriptions. The broad implementation hypothesis applies to any observed attempt. Passed and failed attempts activate general progress and knowledge-gap cues. Task-specific cues include loops, indexing, feedback, output and same-problem edits. During retrieval these task-specific cues are restricted to the latest observed problem, so candidates can leave and later re-enter. A cue never creates a new memory entry at inference. The rule catalogue is an illustrative engineering choice. Results from this mode cannot establish the performance of a frozen LLM.

**LLM** uses a chat-completions endpoint with temperature zero. Select this backend explicitly. The default model name follows the manuscript. The API base URL is resolved from the constructor, then `OPENAI_BASE_URL`, then `https://api.openai.com/v1`. Supply a base ending at the API version, without the chat-completions suffix.

| Endpoint | Python constructor | Credential environment variable |
| --- | --- | --- |
| Default hosted provider | `Agent(backend="llm", model="gpt-4o-mini")` | `OPENAI_API_KEY` |
| Other HTTPS provider | `Agent(backend="llm", model=model_id, base_url=provider_url)` | `TCECH_API_KEY` |
| Local server | `Agent(backend="llm", model=model_id, base_url="http://127.0.0.1:8000/v1")` | `TCECH_API_KEY` if required |

The hosted modes send code, task descriptions, problem IDs, language, observed verdicts, feedback and change summaries to the configured provider. Event IDs are remapped to local aliases for the request. Learner and submission ID fields are excluded. Source text itself may contain personal details. Use approved data and review these fields before opting in. The offline mode makes no API calls.

## Templates and output checks

- [Induce](../tcech/prompts/induce.txt) proposes reusable explanations from each training trajectory. Each proposal cites at least one event in that trajectory.
- [Canonicalize](../tcech/prompts/canonicalize.txt) groups equivalent descriptions, preserves distinct mechanisms and can reject unsuitable entries. Whitespace-normalized exact duplicates are removed first. Each merge request processes up to 64 new descriptions together with every existing representative. This is a request batching choice. Memory size and candidate count have no separate hard cap. Every input ID must occur exactly once across the returned groups and rejections.
- [Retrieve](../tcech/prompts/retrieve.txt) selects memory IDs and supporting events from the observed prefix. Unknown hypotheses, unseen event pointers, malformed structures and empty candidate sets fail explicitly. Structural validation cannot verify the pedagogical correctness of the selected explanations.

The client expects JSON in the assistant message content. Use a server that can accommodate the longest complete training trajectory and retrieval prefix with its memory. The code does not truncate histories to fit a context window. Without a cache, induction makes one request per training learner plus merge requests, and retrieval makes one request per observed prefix. Costs can grow rapidly on long trajectories. Record the exact model snapshot, prompt texts, frozen memory and candidate mappings for repeat runs. Temperature zero alone does not ensure identical responses.
