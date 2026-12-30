"""Prepare one immutable candidate cache for repeated runs and ablations."""

import json
from pathlib import Path
from random import Random

import torch
from torch.nn.utils.rnn import pad_sequence

from . import data, features
from .agent import Agent
from .encoding import Vectorizer

KEYS = ("features", "problem", "observed", "target_problem", "candidates", "verdict")


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def fresh(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory: {path}")
    return path


def tensorize(trajectory, manifest, agent, vectorizer, next_id=None):
    """Use every observed prefix. For live prediction, reserve a final unlabeled target."""
    live = next_id is not None
    observed = trajectory if live else trajectory[:-1]
    if not observed:
        raise ValueError("No history before the target")
    past = features.events(observed, manifest["parser"])
    targets = trajectory[1:]
    if live:
        targets = targets + [{"submission_id": None, "problem_id": next_id, "passed": -1}]
    vocab, memory = manifest["problems"], manifest["memory"]
    ids = [row["id"] for row in memory]
    masks = []
    # Keep the latest supporting event per hypothesis for compact audit trails.
    evidence = []
    for candidates in agent.prefixes(past, memory):
        masks.append([key in candidates for key in ids])
        evidence.append({k: refs[-1] for k, refs in candidates.items()})
    return {
        "learner_id": trajectory[0]["learner_id"],
        "history_ids": [r["submission_id"] for r in observed],
        "submission_ids": [r["submission_id"] for r in targets],
        "problem_ids": [r["problem_id"] for r in targets],
        "latest_evidence": evidence,
        "features": vectorizer.history(past),
        "problem": torch.tensor([vocab.get(r["problem_id"], 0) for r in observed]),
        "observed": torch.tensor([r["passed"] for r in observed]),
        "target_problem": torch.tensor([vocab.get(r["problem_id"], 0) for r in targets]),
        "candidates": torch.tensor(masks, dtype=torch.bool),
        "verdict": torch.tensor([r["passed"] for r in targets]),
    }


def collate(tracks, device):
    return {
        key: pad_sequence(
            [x[key] for x in tracks], batch_first=True, padding_value=-1 if key == "verdict" else 0
        ).to(device)
        for key in KEYS
    }


def prepare(
    source,
    out,
    *,
    test_data=None,
    test_fraction=0.2,
    split_seed=42,
    sample_test=None,
    parser="lexical",
    backend="offline",
    llm="gpt-4o-mini",
    width=256,
    code_model=None,
    text_model=None,
    limit=256,
):
    """No held-out event participates in memory or vocabulary construction."""
    if test_data is None:
        train, test = data.split(data.load(source), test_fraction, split_seed)
    else:
        train, test = data.load(source), data.load(test_data)
        for key in ("learner_id", "submission_id"):
            seen = {r[key] for t in train for r in t}
            if any(r[key] in seen for t in test for r in t):
                raise ValueError(f"Train/test overlap in {key}")
    for name, group in (("train", train), ("test", test)):
        if any(r.get("split", name) != name for t in group for r in t):
            raise ValueError("Conflicting split labels. Pass separate training and test files.")
    if any(len(t) < 2 for group in (train, test) for t in group):
        raise ValueError("Training and test trajectories each need at least two submissions")
    if sample_test is not None:
        if not 1 <= sample_test <= len(test):
            raise ValueError("The requested sample must fit the held-out learner count")
        test = Random(split_seed).sample(test, sample_test)
    root = fresh(out)
    agent = Agent(backend, model=llm)
    vectorizer = Vectorizer(width, code_model, text_model, limit)
    memory = agent.build(features.events(t, parser) for t in train)
    vocab = sorted({r["problem_id"] for t in train for r in t})
    meta = {
        "format": 1,
        "parser": parser,
        "backend": backend,
        "llm": llm if backend == "llm" else None,
        "width": width,
        "limit": limit,
        "code_model_required": bool(code_model),
        "code_snapshot": vectorizer.code.snapshot_id if vectorizer.code else None,
        "text_snapshot": vectorizer.text.snapshot_id if vectorizer.text else None,
        "code_model_name": Path(code_model).name if code_model else None,
        "text_model_name": Path(text_model).name if text_model else None,
        "problems": {key: n for n, key in enumerate(vocab, 1)},
        "memory": memory,
        "split_seed": split_seed,
        "test_fraction": None if test_data else test_fraction,
        "sample_test": sample_test,
    }
    # Keep the demo label if its files are reused in a separate training run.
    if any(
        row.get("includes_synthetic_demo") is True
        for group in (train, test)
        for history in group
        for row in history
    ):
        meta["includes_synthetic_demo"] = True
    torch.save(vectorizer.memory(memory), root / "memory.pt")
    for name, group in (("train", train), ("test", test)):
        (root / name).mkdir()
        meta[name] = []
        for n, trajectory in enumerate(group):
            track = tensorize(trajectory, meta, agent, vectorizer)
            meta["input_size"] = track["features"].size(-1)
            torch.save(track, root / name / f"{n:07}.pt")
            meta[name].append({"learner_id": track["learner_id"], "steps": len(trajectory) - 1})
    # A missing manifest signals an interrupted run.
    write_json(root / "manifest.json", meta)
    return {
        **{name: len(meta[name]) for name in ("train", "test")},
        "hypotheses": len(memory),
        "problems": len(vocab),
    }


def batches(root, name, count, batch_size, device, rng=None):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    order = list(range(count))
    if rng is not None:
        rng.shuffle(order)
    for j in range(0, count, batch_size):
        tracks = [
            torch.load(Path(root) / name / f"{i:07}.pt", weights_only=True, map_location="cpu")
            for i in order[j : j + batch_size]
        ]
        yield tracks, collate(tracks, device)
