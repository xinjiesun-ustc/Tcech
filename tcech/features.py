"""Observed-only events for the historical encoder and traceable evidence."""

import re
from collections import Counter
from functools import lru_cache
from importlib import import_module

from .data import LANGUAGES, Trajectory

_TOKEN = re.compile(r"\w+|===|!==|==|!=|<=|>=|\+\+|--|&&|\|\||\S")
_GRAMMARS = {name: "tree_sitter_" + name.lower() for name in LANGUAGES}
_SUMMARY_LIMIT = 12


@lru_cache(maxsize=4)
def _parser(language: str):
    try:
        from tree_sitter import Language, Parser

        grammar = import_module(_GRAMMARS[language])
    except ImportError as exc:
        raise ImportError(
            f"tree_sitter mode needs tree-sitter and {_GRAMMARS[language].replace('_', '-')}"
        ) from exc
    return Parser(Language(grammar.language()))


def _structure(code: str, language: str) -> tuple[Counter, bool]:
    """Capture syntax edges, including operator nodes and child roles."""
    root = _parser(language).parse(code.encode("utf-8")).root_node
    counts = Counter()
    pending = [root]
    while pending:
        node = pending.pop()
        for i, child in enumerate(node.children):
            role = node.field_name_for_child(i) or "_"
            counts[f"{node.type}/{role}/{child.type}"] += 1
            if child.child_count:
                pending.append(child)
    return counts, root.has_error


def _delta(kind: str, old: Counter, new: Counter) -> list[str]:
    """Record signed count differences without serializing the entire tree."""
    result = []
    for sign, diff in (("-", old - new), ("+", new - old)):
        for key, count in diff.most_common(_SUMMARY_LIMIT):
            label = f"{kind}{sign}:{key[:96]}"
            result.append(label if count == 1 else f"{label}*{count}")
        if len(diff) > _SUMMARY_LIMIT:
            result.append(f"{kind}{sign}:more={len(diff) - _SUMMARY_LIMIT}")
    return result


def events(trajectory: Trajectory, parser: str = "lexical") -> list[dict]:
    """Encode each observed submission once, never looking at later rows."""
    if parser not in ("lexical", "tree_sitter"):
        raise ValueError("parser must be 'lexical' or 'tree_sitter'")
    result = []
    previous = None
    previous_words, previous_tree = Counter(), Counter()
    for index, row in enumerate(trajectory, start=1):
        code, language = row["code"], row["language"]
        if language not in LANGUAGES:
            raise ValueError(f"unsupported language {language!r}")
        words = Counter(_TOKEN.findall(code))
        changes = [f"parser:{parser}"]
        if previous is None:
            changes.append("initial")
        else:
            same = row["problem_id"] == previous["problem_id"]
            changes.append("same_problem" if same else "problem_switch")
            changes.append(f"verdict:{previous['passed']}->{row['passed']}")
            for key in ("code", "feedback", "language"):
                state = "unchanged" if row.get(key, "") == previous.get(key, "") else "changed"
                changes.append(f"{key}:{state}")
        changes.extend(_delta("token", previous_words, words))
        if parser == "tree_sitter":
            tree, has_error = _structure(code, language)
            changes.append("parse:error" if has_error else "parse:ok")
            changes.extend(_delta("ast", previous_tree, tree))
            previous_tree = tree
        result.append(
            {
                "event_id": f"e{index}",
                "problem_id": row["problem_id"],
                "language": language,
                "code": code,
                "passed": row["passed"],
                "feedback": row.get("feedback", ""),
                "changes": " ".join(changes),
                "description": row.get("description", ""),
            }
        )
        previous_words, previous = words, row
    return result


def tokens(event: dict) -> list[str]:
    """Namespaced features for a single event. Excludes IDs used only for tracing."""
    result = [
        "problem:" + event["problem_id"],
        "language:" + event["language"],
        f"passed:{event['passed']}",
    ]
    result.extend("feedback:" + word for word in _TOKEN.findall(event["feedback"]))
    result.extend("change:" + word for word in event["changes"].split())
    result.extend("code:" + word for word in _TOKEN.findall(event["code"]))
    return result
