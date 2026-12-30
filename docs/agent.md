# CH-Agent

CH-Agent builds a hypothesis memory from training histories and retrieves candidates for each observed prefix (Section 4.2). The three prompt templates and the offline rules were written for this implementation.

## Memory and retrieval

Split the data by learner before calling `Agent.build`. Supply one chronological trajectory per training learner. If an event carries a `split` field, induction accepts only `train`. For unlabeled events, the caller must enforce the partition. Freeze the resulting memory for all splits of the run.

Given learner-disjoint lists of normalized trajectories, the following code retrieves candidates after the first observed submission.

```python
from tcech.agent import Agent
from tcech.features import events

agent = Agent()
memory = agent.build(events(rows) for rows in train_trajectories)
observed = events(test_trajectories[0][:1])
candidates = agent.retrieve(observed, memory)
```

At step *t*, `retrieve` sees only events through *t*. The predictor receives the next problem ID separately. Retrieval returns a dictionary of hypothesis IDs and supporting event IDs in memory order. Repeated entries merge, and all distinct candidates remain available. The model scores candidates from observed events and ignores LLM confidence scores.

`agent.prefixes(history, memory)` yields an independent mapping for each prefix. The offline backend scans each submission once and tracks evidence by problem. Processing each mapping as it arrives avoids storing repeated evidence lists. The LLM backend sends each prefix on demand.

LLM hypothesis IDs depend on the canonical descriptions in a given memory. Align expert labels to the corresponding IDs before comparing independently built memories.

## Offline rules

The default backend makes no network requests. During training, observed cues activate entries in a fixed set of English descriptions. Every attempt supports a general implementation hypothesis. Passes and failures activate progress and knowledge-gap cues, respectively.

Loop bounds, indexing, compiler or runtime feedback, output and code revisions activate problem-specific cues. Retrieval uses those cues for the most recently observed problem, so a candidate can disappear and return when the learner switches problems. Inference cannot add memory entries. Offline scores measure the rule-based configuration only.

## LLM backend

Select `--agent llm` to use chat completions at temperature zero. The default model is `gpt-4o-mini`. The client resolves the API base URL from the constructor, then `OPENAI_BASE_URL`, then `https://api.openai.com/v1`. It appends `/chat/completions` to that base.

| Endpoint | Python constructor | Credential environment variable |
| --- | --- | --- |
| Default hosted provider | `Agent(backend="llm", model="gpt-4o-mini")` | `OPENAI_API_KEY` |
| Other HTTPS provider | `Agent(backend="llm", model=model_id, base_url=provider_url)` | `TCECH_API_KEY` |
| Local server | `Agent(backend="llm", model=model_id, base_url="http://127.0.0.1:8000/v1")` | `TCECH_API_KEY` if required |

**Data sent to the endpoint.** Requests include code, task descriptions, problem IDs, language, observed verdicts, feedback and change summaries. The client aliases event IDs and omits the learner and submission ID fields. Source text can still contain identifying details. Review the payload and confirm permission to share the data before enabling this mode.

## Prompt templates and response checks

The client expects JSON in the assistant message content.

- [Induction](../tcech/prompts/induce.txt) proposes explanations for each training trajectory. Each proposal must cite at least one event in that trajectory.
- [Canonicalization](../tcech/prompts/canonicalize.txt) groups equivalent descriptions and rejects unsuitable entries. The client first normalizes whitespace and removes exact duplicates. Each request includes up to 64 new descriptions and all existing representatives. Each input ID must occur once among the groups and rejections. The batch limit leaves memory size and candidate count unrestricted.
- [Retrieval](../tcech/prompts/retrieve.txt) selects memory IDs and supporting events. The client rejects unknown IDs, unseen events, malformed responses and empty candidate sets. These checks establish structural consistency only. Assessing educational validity requires separate evidence.

Without a cache, induction requires one request per training learner plus merge requests. Retrieval requires one request per observed prefix. Long histories can be expensive. The server must accommodate complete trajectories, the largest merge request and each retrieval prefix with its memory. CH-Agent never truncates histories.

Record the model snapshot, prompts, frozen memory and candidate mappings. Responses can vary even at temperature zero. Reuse a prepared cache to compare runs with identical candidate sets.
