"""Arithmetic checks on the published illustration, and an independent toy run."""

from pathlib import Path

import torch

from .belief import entropy, forecast
from .cache import fresh, prepare, write_jsonl
from .engine import predict, train
from .model import ModelConfig


def cases():
    """Replay four displayed categories only. 'Others' is an aggregate."""
    pi = torch.tensor([[0.38, 0.34, 0.20, 0.08], [0.40, 0.33, 0.23, 0.04]], dtype=torch.float64)
    p = torch.tensor([[0.18, 0.71, 0.44, 0.22], [0.14, 0.28, 0.82, 0.31]], dtype=torch.float64)
    pred = forecast(pi.log(), torch.stack((1 - p, p), -1).log(), pi > 0, 1.0)
    validated, _ = pred.observe(torch.ones(2, dtype=torch.long))
    labels = ["h1", "h2", "h3", "Others"]
    return [
        {
            "case": i + 1,
            "source": "Figure 7, rounded inputs. Entropies refer to the four displayed groups only.",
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
    """Synthetic short histories for installation tests, unrelated to CodeNet."""
    examples = [
        ("sum", "print(sum(range(n)))", 0),
        ("sum", "print(sum(range(n + 1)))", 1),
        ("first", "print(a[1])", 0),
        ("first", "print(a[0])" if learner % 2 else "print(a[-1])", learner % 2),
        ("format", "print('no')", 0),
        ("format", "print('NO')", 1),
    ]
    if learner % 3 == 1:
        examples.pop(3)
    return [
        dict(
            learner_id=f"toy-{learner}",
            submission_id=f"s{learner}-{i}",
            timestamp=i,
            language="Python",
            problem_id=problem,
            code=code,
            passed=label,
            feedback="Accepted" if label else "Wrong Answer",
        )
        for i, (problem, code, label) in enumerate(examples)
    ]


def demo(out):
    root = fresh(Path(out))
    write_jsonl(root / "train.jsonl", (r for n in range(6) for r in toy(n)))
    write_jsonl(root / "test.jsonl", toy(6) + toy(7))
    write_jsonl(root / "history.jsonl", toy(6)[:-1])
    split = prepare(root / "train.jsonl", root / "cache", test_data=root / "test.jsonl", width=64)
    train(root / "cache", root / "run", config=ModelConfig(hidden=16, layers=1), epochs=2)
    result = predict(root / "run" / "seed-42" / "model.pt", root / "history.jsonl", "format")
    return {
        "notice": "Synthetic smoke test only. Do not report these scores as AIZU results.",
        "data": split,
        "directory": str(root),
        "forecast": result,
    }
