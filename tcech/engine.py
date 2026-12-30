"""Fit on submission verdicts. Expert annotations are used only in evaluation."""

import json
import math
import statistics
from dataclasses import asdict
from pathlib import Path
from random import Random

import torch

from .agent import Agent
from .belief import display
from .cache import batches, collate, fresh, tensorize, write_json, write_jsonl
from .data import load
from .encoding import Vectorizer
from .metrics import evaluate
from .model import TCECH, ModelConfig


def records(model, tracks, batch, *, last_only=False):
    """Report the full distribution over active candidates for each forecast."""
    with torch.inference_mode():
        prediction = {key: val.cpu() for key, val in model(**batch).items()}
    memory_ids = [x["id"] for x in model.entries]
    for i, track in enumerate(tracks):
        length = len(track["verdict"])
        for t in range(length - 1 if last_only else 0, length):
            indices = track["candidates"][t].nonzero().flatten().tolist()

            def mapping(name, i=i, t=t, indices=indices):
                return {memory_ids[j]: float(prediction[name][i, t, j]) for j in indices}

            target = int(track["verdict"][t])
            refs = track["latest_evidence"][t]
            row = {
                "learner_id": track["learner_id"],
                "history_end": track["history_ids"][t],
                "problem_id": track["problem_ids"][t],
                "known_problem": bool(track["target_problem"][t]),
                "prior": mapping("prior"),
                "conditional_pass": mapping("conditional"),
                "p_pass": float(prediction["p_pass"][i, t]),
                "expected_gain": float(prediction["expected_gain"][i, t]),
                "latest_evidence": {
                    key: track["history_ids"][int(ref[1:]) - 1] for key, ref in refs.items()
                },
            }
            if getattr(model, "includes_synthetic_demo", False):
                row["includes_synthetic_demo"] = True
            if target != -1:
                row.update(
                    submission_id=track["submission_ids"][t],
                    passed=target,
                    posterior=mapping("posterior"),
                    observed_reduction=float(prediction["observed_reduction"][i, t]),
                )
            yield row


def network(config, meta, vectors, device):
    model = TCECH(config, meta["input_size"], len(meta["problems"]), vectors)
    model.entries = meta["memory"]
    model.includes_synthetic_demo = meta.get("includes_synthetic_demo", False)
    return model.to(device)


def score_model(model, cache, test_count, batch_size, device, path, annotations, hc_threshold):
    # Keep the detailed distributions only for cases with external endorsements.
    annotated = {(r["learner_id"], r["submission_id"]) for r in (annotations or [])}
    compact = []

    def logged():
        for tracks, batch in batches(cache, "test", test_count, batch_size, device):
            for row in records(model, tracks, batch):
                key = row["learner_id"], row["submission_id"]
                fields = (
                    "learner_id",
                    "submission_id",
                    "p_pass",
                    "passed",
                    "includes_synthetic_demo",
                )
                compact.append(row if key in annotated else {k: row[k] for k in fields if k in row})
                yield row

    write_jsonl(path, logged())
    return evaluate(compact, annotations, hc_threshold)


def train(
    cache,
    out,
    *,
    config=None,
    epochs=5,
    batch_size=4,
    lr=0.001,
    seeds=(42,),
    device="cpu",
    annotations=None,
    hc_threshold=None,
):
    """Use fixed training budgets and evaluate once after the last epoch of each run."""
    config = config or ModelConfig()
    cache = Path(cache)
    meta = json.loads((cache / "manifest.json").read_text(encoding="utf8"))
    vectors = torch.load(cache / "memory.pt", map_location="cpu", weights_only=True)
    if epochs < 1 or batch_size < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("epochs, batch_size and learning rate must be positive")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Choose one or more distinct seeds")
    if hc_threshold is not None and not 0 <= hc_threshold <= 1:
        raise ValueError("The confidence threshold must be in [0,1]")
    root = fresh(out)
    training = dict(
        model=asdict(config),
        seeds=list(seeds),
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
        torch_version=str(torch.__version__),
        hc_threshold=hc_threshold,
    )
    write_json(root / "config.json", training)
    all_metrics = []
    for seed in seeds:
        rng = Random(seed)
        torch.manual_seed(seed)
        model = network(config, meta, vectors, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        run = root / f"seed-{seed}"
        run.mkdir()
        history = []
        model.train()
        for epoch in range(epochs):
            total = 0.0
            steps = 0
            for _, batch in batches(cache, "train", len(meta["train"]), batch_size, device, rng):
                optimizer.zero_grad(set_to_none=True)
                result = model(**batch)
                loss = result["loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                total += result["nll"].detach().sum().item()
                steps += int(result["known"].sum())
            history.append({"epoch": epoch + 1, "steps": steps, "nll": total / steps})
        write_json(run / "train.json", history)
        # No learner lists, raw code or API keys in the inference checkpoint.
        torch.save(
            {
                "meta": {k: v for k, v in meta.items() if k not in ("train", "test")},
                "config": asdict(config),
                "state": model.state_dict(),
            },
            run / "model.pt",
        )
        model.eval()
        scores = score_model(
            model,
            cache,
            len(meta["test"]),
            batch_size,
            device,
            run / "predictions.jsonl",
            annotations,
            hc_threshold,
        )
        write_json(run / "metrics.json", scores)
        all_metrics.append(scores)
    summary = {}
    for metric in ("auc", "accuracy", "nll", "brier", "ece"):
        values = [row[metric] for row in all_metrics if row[metric] is not None]
        summary[metric] = {
            "n": len(values),
            "mean": statistics.mean(values) if values else None,
            "sd": statistics.stdev(values) if len(values) > 1 else None,
        }
    if "includes_synthetic_demo" in meta:
        summary["includes_synthetic_demo"] = meta["includes_synthetic_demo"]
    write_json(root / "summary.json", summary)
    return summary


def predict(
    checkpoint,
    history,
    problem,
    *,
    device="cpu",
    code_model=None,
    display_args=None,
    allow_llm=False,
    top_k=3,
):
    """Forecast for a known task using only completed events of one learner."""
    if not isinstance(problem, str) or not problem.strip() or problem != problem.strip():
        raise ValueError("Provide a nonempty target problem ID")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    trajectories = load(history)
    if len(trajectories) != 1:
        raise ValueError("Supply exactly one learner's observed history")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = data["meta"]
    if meta["backend"] == "llm" and not allow_llm:
        raise ValueError(
            "This checkpoint uses LLM retrieval. Review the endpoint and add --allow-llm to opt in."
        )
    if bool(code_model) != meta["code_model_required"]:
        raise ValueError("Use the same code encoder as in prepare")
    model = network(ModelConfig(**data["config"]), meta, data["state"]["memory"], device)
    model.load_state_dict(data["state"])
    model.eval()
    agent = Agent(meta["backend"], model=meta["llm"])
    vectorizer = Vectorizer(meta["width"], code_model=code_model, limit=meta["limit"])
    if vectorizer.code and vectorizer.code.snapshot_id != meta["code_snapshot"]:
        raise ValueError("The local code encoder files differ from those used for training")
    track = tensorize(trajectories[0], meta, agent, vectorizer, next_id=problem)
    row = next(records(model, [track], collate([track], device), last_only=True))
    if any(event.get("includes_synthetic_demo") is True for event in trajectories[0]):
        row["includes_synthetic_demo"] = True
    row["explanations"] = {
        item["id"]: item["text"] for item in meta["memory"] if item["id"] in row["prior"]
    }
    row["top_k"] = sorted(row["prior"], key=lambda key: (-row["prior"][key], key))[:top_k]
    if display_args is not None:
        row["display"] = display(row["prior"], row["expected_gain"], k=top_k, **display_args)
    return row
