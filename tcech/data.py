"""Validation, chronological grouping and leakage-safe learner splits."""

import json
import math
import random
from collections import defaultdict
from pathlib import Path

LANGUAGES = ("C", "Java", "Python", "JavaScript")
Trajectory = list[dict]


def _normalize(row: dict) -> dict:
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    for key in ("learner_id", "problem_id", "submission_id"):
        value = row.get(key)
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise ValueError(f"expected nonempty {key} without surrounding whitespace")
    if row.get("language") not in LANGUAGES:
        raise ValueError(f"expected a language in {LANGUAGES}")
    if type(row.get("timestamp")) is not int:
        raise ValueError("timestamp must be an integer")
    if type(row.get("passed")) is not int or row["passed"] not in (0, 1):
        raise ValueError("passed must be the integer 0 or 1")
    for key in ("feedback", "description"):
        row.setdefault(key, "")
    for key in ("code", "feedback", "description"):
        if not isinstance(row.get(key), str):
            raise ValueError(f"expected text in {key}")
    return row


def load(path: str | Path) -> list[Trajectory]:
    """Read normalized JSONL, retaining all attempts, including short histories."""
    by_learner = defaultdict(list)
    seen = set()
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = _normalize(json.loads(line))
                sid = row["submission_id"]
                if sid in seen:
                    raise ValueError(f"duplicate submission_id {sid!r}")
                seen.add(sid)
                by_learner[row["learner_id"]].append(row)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if not by_learner:
        raise ValueError(f"{path}: no submissions")
    for history in by_learner.values():
        history.sort(key=lambda row: (row["timestamp"], row["submission_id"]))
    return [by_learner[uid] for uid in sorted(by_learner)]


def split(
    trajectories: list[Trajectory], test_fraction: float = 0.2, seed: int = 42
) -> tuple[list[Trajectory], list[Trajectory]]:
    """Hold out entire learners. All sessions of a learner stay in one split."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    histories = {}
    for history in trajectories:
        if not history or len({row["learner_id"] for row in history}) != 1:
            raise ValueError("each trajectory must contain one learner")
        uid = history[0]["learner_id"]
        if uid in histories:
            raise ValueError("group each learner into a single trajectory before splitting")
        histories[uid] = history
    if len(histories) < 2:
        raise ValueError("at least two learners are required for disjoint splits")
    ids = sorted(histories)
    random.Random(seed).shuffle(ids)
    boundary = min(len(ids) - 1, math.ceil(test_fraction * len(ids)))
    train = [histories[uid] for uid in ids[boundary:]]
    test = [histories[uid] for uid in ids[:boundary]]
    return train, test
