"""Offline training demo and a separate numerical check of Figure 7."""

from pathlib import Path

import torch

from .belief import entropy, forecast
from .cache import fresh, prepare, write_jsonl
from .engine import predict, train
from .model import ModelConfig


def cases():
    """Update the four groups shown in Figure 7 using the rounded values for a pass."""
    pi = torch.tensor([[0.38, 0.34, 0.20, 0.08], [0.40, 0.33, 0.23, 0.04]], dtype=torch.float64)
    p = torch.tensor([[0.18, 0.71, 0.44, 0.22], [0.14, 0.28, 0.82, 0.31]], dtype=torch.float64)
    pred = forecast(pi.log(), torch.stack((1 - p, p), -1).log(), pi > 0, 1.0)
    validated, _ = pred.observe(torch.ones(2, dtype=torch.long))
    labels = ["h1", "h2", "h3", "Others"]
    return [
        {
            "case": i + 1,
            "source": "Figure 7 (rounded inputs, four groups including Others)",
            "calculation": "Bayesian update for a pass, without model inference",
            "before": dict(zip(labels, pi[i].tolist(), strict=True)),
            "conditional_pass": dict(zip(labels, p[i].tolist(), strict=True)),
            "p_pass": float(pred.log_marginal[i, 1].exp()),
            "after_pass": dict(zip(labels, validated[i].tolist(), strict=True)),
            "top1": [labels[pi[i].argmax()], labels[validated[i].argmax()]],
            "expected_gain_grouped": float(pred.information_gain()[i]),
            "observed_reduction_grouped": float((entropy(pi) - entropy(validated))[i]),
        }
        for i in (0, 1)
    ]


def toy(learner):
    """Generate one of eight synthetic histories for the offline demo."""
    # Three independent choices distinguish the histories even with all IDs removed.
    start = "range(n)" if learner & 1 else "range(1, n)"
    index = -1 if learner & 2 else 1
    attempts = [
        ("sum", f"n = int(input())\nprint(sum({start}))", 0),
        ("sum", "n = int(input())\nprint(sum(range(1, n + 1)))", 1),
        ("first", f"a = input().split()\nprint(a[{index}])", 0),
        ("first", "a = input().split()\nprint(a[0])", 1),
    ]
    if learner & 4:
        attempts.append(("format", "print('No')", 0))
    attempts.extend([("format", "print('no')", 0), ("format", "print('NO')", 1)])
    return [
        dict(
            includes_synthetic_demo=True,
            learner_id=f"toy-{learner}",
            submission_id=f"s{learner}-{i}",
            timestamp=i,
            language="Python",
            problem_id=problem,
            code=code,
            passed=label,
            feedback="Accepted" if label else "Wrong Answer",
        )
        for i, (problem, code, label) in enumerate(attempts)
    ]


def demo(out):
    """Train, evaluate and reload a small model without contacting an external service."""
    root = fresh(Path(out))
    write_jsonl(root / "train.jsonl", (r for n in range(6) for r in toy(n)))
    write_jsonl(root / "test.jsonl", toy(6) + toy(7))
    write_jsonl(root / "history.jsonl", toy(6)[:-1])
    split = prepare(root / "train.jsonl", root / "cache", test_data=root / "test.jsonl", width=64)
    train(root / "cache", root / "run", config=ModelConfig(hidden=16, layers=1), epochs=2)
    run = root / "run" / "seed-42"
    result = predict(run / "model.pt", root / "history.jsonl", "format")
    return {
        "includes_synthetic_demo": True,
        "notice": "Offline training example with eight synthetic learner histories.",
        "data": split,
        "directory": str(root),
        "forecast": result,
    }
