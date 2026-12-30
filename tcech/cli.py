"""Command line interface to data preparation, fitting, evaluation and live prediction."""

import argparse
import json
from pathlib import Path

import torch

from .cache import prepare, read_jsonl
from .engine import predict, train
from .examples import cases, demo
from .metrics import evaluate
from .model import VARIANTS, ModelConfig


def parser():
    root = argparse.ArgumentParser(prog="tcech", description=__doc__)
    root.add_argument("--threads", type=int, default=1, help="CPU intra-op threads (default 1)")
    commands = root.add_subparsers(dest="cmd", required=True)
    p = commands.add_parser("demo", help="Train and predict on synthetic data offline")
    p.add_argument("--out", required=True)
    commands.add_parser("cases", help="Check the Bayesian updates using rounded Figure 7 inputs")
    p = commands.add_parser("prepare", help="Freeze the memory, evidence and candidate masks")
    p.add_argument(
        "--data", dest="source", required=True, help="JSONL, all trajectories or training only"
    )
    p.add_argument("--out", required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--test-data", help="Disjoint JSONL. Use --data for training only.")
    group.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--sample-test", type=int, help="Optional fixed number of held-out learners")
    p.add_argument("--parser", choices=("lexical", "tree_sitter"), default="lexical")
    p.add_argument(
        "--agent",
        dest="backend",
        choices=("offline", "llm"),
        default="offline",
        help="llm sends source code and feedback to the configured endpoint",
    )
    p.add_argument("--llm", default="gpt-4o-mini")
    p.add_argument("--code-model", help="Local pretrained encoder directory")
    p.add_argument("--text-model", help="Local pretrained hypothesis encoder directory")
    p.add_argument("--hash-dim", dest="width", type=int, default=256)
    p.add_argument("--max-tokens", dest="limit", type=int, default=256)
    fit = commands.add_parser(
        "train", help="Train a model and score held-out learners once per seed"
    )
    fit.add_argument("--cache", required=True)
    fit.add_argument("--out", required=True)
    fit.add_argument(
        "--seeds", type=lambda arg: tuple(int(n) for n in arg.split(",")), default=(42,)
    )
    fit.add_argument("--epochs", type=int, default=5)
    fit.add_argument("--batch-size", type=int, default=4)
    fit.add_argument("--lr", type=float, default=0.001)
    fit.add_argument("--variant", choices=VARIANTS, default="full")
    for name, value in vars(ModelConfig()).items():
        if name != "variant":
            fit.add_argument("--" + name, type=type(value), default=value)
    score = commands.add_parser("evaluate", help="Score an existing prediction JSONL")
    score.add_argument("--predictions", required=True)
    score.add_argument("--bins", type=int, default=10)
    score.add_argument("--output", help="Optional new JSON report (default: stdout)")
    for sub in (fit, score):
        sub.add_argument("--annotations", help="Evaluation-only expert endorsements, JSONL")
        sub.add_argument("--hc-threshold", type=float, help="Predefined cutoff for Eq. (19)")
    live = commands.add_parser(
        "predict", help="Predict from one observed history and a known problem ID"
    )
    live.add_argument("--checkpoint", required=True)
    live.add_argument("--history", required=True)
    live.add_argument("--problem", required=True)
    live.add_argument("--code-model", help="Same local encoder used in preparation, if any")
    live.add_argument(
        "--allow-llm", action="store_true", help="Consent to retrieval using the LLM endpoint"
    )
    live.add_argument("--top-k", type=int, default=3)
    live.add_argument("--high-entropy", type=float)
    live.add_argument("--low-gain", type=float)
    live.add_argument("--threshold", type=float, help="Display threshold for Eq. (11)")
    for sub in (fit, live):
        sub.add_argument("--device", default="cpu")
    return root


def run(args):
    cmd = args.pop("cmd")
    threads = args.pop("threads")
    if threads < 1:
        raise ValueError("The thread count must be positive")
    torch.set_num_threads(threads)
    if cmd == "demo":
        return demo(**args)
    if cmd == "cases":
        return cases()
    if cmd == "prepare":
        return prepare(**args)
    if cmd in ("train", "evaluate") and args["annotations"]:
        args["annotations"] = read_jsonl(args["annotations"])
    if cmd == "train":
        config = ModelConfig(**{k: args.pop(k) for k in vars(ModelConfig())})
        return train(config=config, **args)
    if cmd == "evaluate":
        destination = args.pop("output")
        scores = evaluate(read_jsonl(args.pop("predictions")), **args)
        if destination:
            with Path(destination).open("x", encoding="utf8") as stream:
                json.dump(scores, stream, allow_nan=False, indent=2)
                stream.write("\n")
            return {"report": destination}
        return scores
    if cmd == "predict":
        display_args = {k: args.pop(k) for k in ("high_entropy", "low_gain", "threshold")}
        if all(value is None for value in display_args.values()):
            display_args = None
        elif any(value is None for value in display_args.values()):
            raise ValueError(
                "For Eq. (11) specify --high-entropy, --low-gain and --threshold together"
            )
        return predict(display_args=display_args, **args)


def main():
    cli = parser()
    try:
        result = run(vars(cli.parse_args()))
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        cli.error(str(exc))
