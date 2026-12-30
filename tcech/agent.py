"""Frozen hypothesis induction and retrieval (Section 4.2).

Only build() sees training trajectories. retrieve() never mutates the supplied
memory and only returns candidate IDs with pointers to already observed events.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Iterator
from importlib.resources import files
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

# Transparent proxy for local development. Only patterns found during build()
# can enter the offline memory. The LLM path does not use this catalogue.
_RULES = {
    "implementation": "The learner may understand the method but be sensitive to a local implementation choice.",
    "knowledge_gap": "The learner may not yet understand a concept required by the task.",
    "progress": "The learner can apply the concepts required for this task.",
    "boundary": "The learner may confuse inclusive and exclusive loop bounds.",
    "indexing": "The learner may misinterpret the origin or range of an index.",
    "syntax": "The learner may have difficulty expressing the intended operation in this language.",
    "runtime": "The learner may overlook cases that cause an invalid operation at runtime.",
    "output": "The learner may overlook an exact output formatting requirement.",
    "revision": "The learner may be using iterative debugging to correct a local mistake.",
}


def _task_cues(event, previous):
    code = event["code"]
    feedback = event["feedback"]
    labels = []
    if re.search(r"\b(for|while|range)\b", code):
        labels.append("boundary")
    if re.search(r"\[[^\]]+\]", code):
        labels.append("indexing")
    if re.search(r"compil|syntax|parse error|indentation|\bce\b", feedback, re.I):
        labels.append("syntax")
    if re.search(r"runtime|exception|segmentation|indexerror|zerodivision|\bre\b", feedback, re.I):
        labels.append("runtime")
    if re.search(r"\b(print|println|printf|puts|cout|console\.log)\b", code):
        labels.append("output")
    if previous and previous["problem_id"] == event["problem_id"] and previous["code"] != code:
        labels.append("revision")
    return labels


def _offline_matches(history):
    """Accumulate global and per-task evidence. Lists here are private live views."""
    general, tasks = {}, {}
    previous = None
    for event in history:
        eid = event["event_id"]
        general.setdefault("implementation", []).append(eid)
        outcome = "progress" if event["passed"] else "knowledge_gap"
        general.setdefault(outcome, []).append(eid)
        current = tasks.setdefault(event["problem_id"], {})
        for label in _task_cues(event, previous):
            current.setdefault(label, []).append(eid)
        previous = event
        yield {**general, **current}


def _observed(history, training=False):
    """Validate and allowlist fields lazily, one observation at a time."""
    seen = set()
    for event in history:
        if training and event.get("split", "train") != "train":
            raise ValueError("Memory induction accepts training events only")
        original = event["event_id"]
        if not isinstance(original, str) or not original.strip() or original in seen:
            raise ValueError("Expected a distinct nonempty event_id for each event")
        seen.add(original)
        if event["passed"] not in (0, 1):
            raise ValueError("Expected an observed pass/fail value")
        row = {
            k: str(event.get(k) or "")
            for k in ("problem_id", "language", "code", "feedback", "changes", "description")
        }
        yield dict(row, event_id=original, passed=int(event["passed"]))


def _events(history, training=False):
    """Keep external identifiers local by aliasing the new event dictionaries."""
    events, pointers = [], {}
    for n, row in enumerate(_observed(history, training), start=1):
        local = f"e{n}"
        pointers[local] = row["event_id"]
        row["event_id"] = local
        events.append(row)
    if not events:
        raise ValueError("A trajectory requires at least one observed event")
    return events, pointers


def _array(obj, name):
    if not isinstance(obj, dict) or not isinstance(obj.get(name), list):
        raise ValueError(f"Expected an array named {name!r}")
    return obj[name]


def _grounded(result, field, events):
    valid = {e["event_id"] for e in events}
    for row in _array(result, field):
        cited = _array(row, "evidence")
        if not cited or any(not isinstance(x, str) or x not in valid for x in cited):
            raise ValueError(f"Unknown or missing event reference in {field}")
        yield row, cited


def _nonempty(mapping):
    if not mapping:
        raise ValueError("No supported hypotheses. Check the training evidence and memory.")
    return mapping


def _entries(memory):
    entries = {}
    for item in memory:
        key, text = item["id"], item["text"]
        if (
            not isinstance(key, str)
            or not key.strip()
            or key in entries
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError("Expected distinct memory IDs and nonempty descriptions")
        entries[key] = text
    return _nonempty(entries)


def _offline(history, memory, *, last_only):
    entries = _entries(memory)
    for n, found in enumerate(_offline_matches(_observed(history)), start=1):
        if last_only and n < len(history):
            continue
        # A subsequent event or a caller editing one snapshot must not affect others.
        yield _nonempty({key: found[key].copy() for key in entries if key in found})


def _merge(proposals, response):
    """Check a partition of proposal IDs, accepting only existing representatives."""
    groups = _array(response, "groups")
    if any(not isinstance(g, list) or not g for g in groups):
        raise ValueError("Each canonicalization group must be a nonempty array")
    ids = [i for g in groups for i in g] + _array(response, "reject")
    if any(not isinstance(i, str) for i in ids) or sorted(ids) != sorted(proposals):
        raise ValueError("Canonicalization must account for every proposal exactly once")
    return [proposals[g[0]] for g in groups]


class Agent:
    """Offline cue matcher or opt-in chat-completions client. No trainable weights."""

    def __init__(self, backend="offline", model="gpt-4o-mini", base_url=None):
        if backend not in ("offline", "llm"):
            raise ValueError("backend must be 'offline' or 'llm'")
        self.backend = backend
        self.model = model
        self.base_url = (
            base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")

    def _chat(self, stage, payload):
        url = urlsplit(self.base_url)
        local = url.hostname in ("localhost", "127.0.0.1", "::1")
        if not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("Expected a base API URL without credentials, query or fragment")
        if url.scheme != "https" and not (local and url.scheme == "http"):
            raise ValueError("Use HTTPS for non-local endpoints")
        variable = "OPENAI_API_KEY" if url.netloc == "api.openai.com" else "TCECH_API_KEY"
        key = os.getenv(variable)
        if not local and not key:
            raise ValueError(f"Set {variable} before using this endpoint")

        template = (files("tcech") / "prompts" / (stage + ".txt")).read_text(encoding="utf-8")
        request = Request(
            self.base_url + "/chat/completions",
            headers={"Content-Type": "application/json"},
            data=json.dumps(
                {
                    "model": self.model,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": template},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                }
            ).encode("utf-8"),
        )
        if key:
            request.add_unredirected_header("Authorization", f"Bearer {key}")
        try:
            with urlopen(request, timeout=120) as response:
                envelope = json.load(response)
            return json.loads(envelope["choices"][0]["message"]["content"])
        except HTTPError as exc:
            raise RuntimeError(f"CH-Agent {stage} request failed (HTTP {exc.code})") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"CH-Agent {stage} request failed") from exc
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"Expected JSON chat output from {stage}") from exc

    def build(self, trajectories: Iterable[list[dict]]) -> list[dict]:
        """Construct B from the training partition only. Store no raw trajectory."""
        observed = set()
        for trajectory in trajectories:
            events, _ = _events(trajectory, training=True)
            if self.backend == "offline":
                for active in _offline_matches(events):
                    observed.update(active)
                continue
            response = self._chat("induce", {"events": events})
            for row, _ in _grounded(response, "hypotheses", events):
                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Expected a nonempty hypothesis description")
                observed.add(" ".join(text.split()))
        _nonempty(observed)
        if self.backend == "offline":
            return [{"id": key, "text": text} for key, text in _RULES.items() if key in observed]

        # Bound the number of new proposals in a merge request. All existing
        # representatives remain visible for cross-batch synonym resolution.
        descriptions = sorted(observed)
        unique = []
        for start in range(0, len(descriptions), 64):
            batch = unique + descriptions[start : start + 64]
            proposals = {f"p{i}": s for i, s in enumerate(batch, 1)}
            result = self._chat("canonicalize", {"proposals": proposals})
            unique = _merge(proposals, result)
        return [{"id": f"h{i}", "text": s} for i, s in enumerate(sorted(_nonempty(unique)), 1)]

    def retrieve(self, history: list[dict], memory: list[dict]) -> dict[str, list[str]]:
        """Retrieve C_t from the observed prefix. All supported distinct IDs survive."""
        if self.backend == "offline":
            if not history:
                raise ValueError("A trajectory requires at least one observed event")
            return next(_offline(history, memory, last_only=True))
        events, pointers = _events(history)
        entries = _entries(memory)
        response = self._chat("retrieve", {"memory": entries, "events": events})
        found = {}
        for row, cited in _grounded(response, "candidates", events):
            key = row.get("id")
            if not isinstance(key, str) or key not in entries:
                raise ValueError("CH-Agent returned an ID outside the frozen memory")
            found.setdefault(key, []).extend(cited)

        # Preserve memory and historical order, independent of the LLM's answer order.
        selected = {}
        for key in entries:
            if key in found:
                ids = set(found[key])
                selected[key] = [original for local, original in pointers.items() if local in ids]
        return _nonempty(selected)

    def prefixes(self, history: list[dict], memory: list[dict]) -> Iterator[dict[str, list[str]]]:
        """Yield independent candidate snapshots for prefix lengths 1 through len(history)."""
        if not history:
            return
        if self.backend == "offline":
            yield from _offline(history, memory, last_only=False)
        else:
            for n in range(1, len(history) + 1):
                yield self.retrieve(history[:n], memory)
