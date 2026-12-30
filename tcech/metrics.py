"""Outcome and expert evaluation for a single TCECH dataset and configuration."""

from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import groupby
from math import fsum, isclose, isfinite, log
from numbers import Real
from typing import NamedTuple

import numpy as np


def _number(value, name):
    if not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _prob(value, name):
    p = _number(value, name)
    if not 0 <= p <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return p


def _key(row):
    key = row.get("learner_id"), row.get("submission_id")
    if not all(isinstance(k, str) and k.strip() for k in key):
        raise ValueError("learner_id and submission_id must be nonempty strings")
    return key


def _auc(pairs):
    """Probability that a pass outranks a failure, scoring ties as half wins."""
    negatives = wins = 0
    for _, group in groupby(sorted(pairs), key=lambda pair: pair[0]):
        positives = failures = 0
        for _, label in group:
            positives += label
            failures += 1 - label
        wins += positives * (negatives + 0.5 * failures)
        negatives += failures
    comparisons = negatives * (len(pairs) - negatives)
    return wins / comparisons if comparisons else None


def _outcomes(pairs, bins):
    n = len(pairs)
    edges = [i / bins for i in range(1, bins)]
    groups = [[] for _ in range(bins)]
    for p, y in pairs:
        groups[bisect_right(edges, p)].append((p, y))
    calibration = []
    ece = 0.0
    for i, group in enumerate(groups):
        size = len(group)
        mean = fsum(p for p, _ in group) / size if size else None
        rate = sum(y for _, y in group) / size if size else None
        if size:
            ece += size * abs(mean - rate) / n
        calibration.append(
            {
                "lower": i / bins,
                "upper": (i + 1) / bins,
                "n": size,
                "mean_p_pass": mean,
                "pass_rate": rate,
            }
        )
    return {
        "n": n,
        "auc": _auc(pairs),
        "accuracy": sum((p >= 0.5) == y for p, y in pairs) / n,
        "nll": -fsum(log(max(p if y else 1 - p, 1e-15)) for p, y in pairs) / n,
        "brier": fsum((p - y) ** 2 for p, y in pairs) / n,
        "ece": ece,
        "calibration": calibration,
    }


def _support(votes):
    if not isinstance(votes, list) or not votes:
        raise ValueError("endorsements must list each assessing expert's choices")
    counts = Counter()
    for choices in votes:
        if not isinstance(choices, list) or not all(
            isinstance(h, str) and h.strip() for h in choices
        ):
            raise ValueError("each expert must provide a list of hypothesis IDs")
        counts.update(set(choices))
    # Eq. (17): an expert can support several explanations. Do not normalize
    # these fractions across hypotheses, even when their sum exceeds one.
    weights = [count / len(votes) for count in counts.values()]
    ambiguity = -fsum(w * log(w) for w in weights)
    return set(counts), ambiguity


def _distribution(weights):
    if not isinstance(weights, dict) or not weights:
        raise ValueError("expected nonempty hypothesis probability map")
    if not all(isinstance(h, str) and h.strip() for h in weights):
        raise ValueError("hypothesis IDs must be nonempty strings")
    probs = {h: _prob(p, "hypothesis probability") for h, p in weights.items()}
    total = fsum(probs.values())
    if not isclose(total, 1.0, abs_tol=1e-6):
        raise ValueError("hypothesis probabilities must sum to one")
    return {h: p / total for h, p in probs.items()}


def _entropy(probs):
    return -fsum(p * log(p) for p in probs.values() if p)


class _Agreement(NamedTuple):
    top1: int
    top3: int
    mass: float
    confidence: float


def _agreement(probs, endorsed):
    ranked = sorted(probs, key=lambda h: (-probs[h], h))
    return _Agreement(
        int(ranked[0] in endorsed),
        int(any(h in endorsed for h in ranked[:3])),
        fsum(probs.get(h, 0.0) for h in endorsed),  # Eq. (18)
        probs[ranked[0]],
    )


class _Case(NamedTuple):
    ambiguity: float
    expected_gain: float
    observed_reduction: float
    before: _Agreement
    after: _Agreement


def _case(row, votes):
    endorsed, ambiguity = _support(votes)
    prior = _distribution(row.get("prior"))
    post = _distribution(row.get("posterior"))
    if prior.keys() != post.keys():
        raise ValueError("the candidate IDs must be identical before and after updating")
    entropy = _entropy(prior)
    gain = _number(row.get("expected_gain"), "expected_gain")
    if not -1e-5 <= gain <= min(entropy, log(2)) + 1e-5:
        raise ValueError("expected_gain is inconsistent with a binary outcome")
    observed = _number(row.get("observed_reduction"), "observed_reduction")
    if not isclose(observed, entropy - _entropy(post), abs_tol=1e-5):
        raise ValueError("observed_reduction disagrees with the two distributions")
    return _Case(
        ambiguity,
        max(0.0, gain),
        observed,
        _agreement(prior, endorsed),
        _agreement(post, endorsed),
    )


def _summary(scores):
    n = len(scores)
    hit1 = sum(s.top1 for s in scores)
    hit3 = sum(s.top3 for s in scores)
    return {
        "top1": hit1 / n if n else None,
        "top3": hit3 / n if n else None,
        "mass": fsum(s.mass for s in scores) / n if n else None,
        "top3_minus_top1": (hit3 - hit1) / n if n else None,
        "rescue": (hit3 - hit1) / (n - hit1) if n > hit1 else None,
    }


def _paired(deltas):
    n = len(deltas)
    up = sum(d > 1e-7 for d in deltas)
    down = sum(d < -1e-7 for d in deltas)
    counts = {"improved": up, "unchanged": n - up - down, "worsened": down}
    return {"counts": counts, "rates": {k: v / n for k, v in counts.items()}}


def _groups(cases, field, labels):
    """Bin by the midpoint of the empirical rank interval, preserving ties."""
    ordered = sorted(getattr(c, field) for c in cases)
    by_group = {label: [] for label in labels}
    for case in cases:
        value = getattr(case, field)
        twice_rank = bisect_left(ordered, value) + bisect_right(ordered, value)
        index = twice_rank * len(labels) // (2 * len(cases))
        by_group[labels[index]].append(case)
    return by_group


def _ambiguity_summary(cases):
    scores = [c.before for c in cases]
    summary = _summary(scores)
    n = len(scores)
    summary.update(n=n, mean_ambiguity=fsum(c.ambiguity for c in cases) / n if n else None)
    if not n:
        summary["bootstrap_95"] = None
        return summary
    # Resample intact cases jointly for the three pre-update metrics in Fig. 4.
    values = np.asarray([s[:3] for s in scores])
    rng = np.random.default_rng(42)
    samples = np.array([values[rng.integers(n, size=n)].mean(axis=0) for _ in range(1000)])
    intervals = np.quantile(samples, [0.025, 0.975], axis=0).T
    summary["bootstrap_95"] = dict(zip(("top1", "top3", "mass"), intervals.tolist(), strict=True))
    return summary


def _gain_summary(cases):
    n = len(cases)
    return {
        "n": n,
        "expected_gain": fsum(c.expected_gain for c in cases) / n if n else None,
        "observed_reduction": fsum(c.observed_reduction for c in cases) / n if n else None,
    }


def _experts(cases, threshold):
    # Eq. (19) selects the top-ranked explanation before observing the target verdict.
    before = [c.before for c in cases]
    selected = [s for s in before if threshold is not None and s.confidence >= threshold]
    errors = sum(1 - s.top1 for s in selected)
    groups = _groups(cases, "ambiguity", ("low", "medium", "high"))
    quartiles = _groups(cases, "expected_gain", ("Q1", "Q2", "Q3", "Q4"))
    return {
        "n": len(cases),
        "before": _summary(before),
        "after": _summary([c.after for c in cases]),
        "paired": {
            "top1": _paired([c.after.top1 - c.before.top1 for c in cases]),
            "mass": _paired([c.after.mass - c.before.mass for c in cases]),
        },
        "ambiguity_groups": {name: _ambiguity_summary(g) for name, g in groups.items()},
        "gain_quartiles": {name: _gain_summary(g) for name, g in quartiles.items()},
        "hcer": {
            "threshold": threshold,
            "denominator": len(selected) if threshold is not None else None,
            "errors": errors if threshold is not None else None,
            "rate": errors / len(selected) if selected else None,
        },
    }


def evaluate(
    rows: list[dict],
    annotations: list[dict] | None = None,
    hc_threshold: float | None = None,
    bins: int = 10,
) -> dict:
    """Score one dataset and model run. See docs/evaluation.md for the input schema."""
    if not rows:
        raise ValueError("at least one prediction is required")
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be a positive integer")
    if hc_threshold is not None:
        hc_threshold = _prob(hc_threshold, "hc_threshold")
    indexed = {}
    pairs = []
    for row in rows:
        key = _key(row)
        if key in indexed:
            raise ValueError(f"duplicate prediction for {key}")
        indexed[key] = row
        label = row.get("passed")
        if label not in (0, 1):
            raise ValueError(f"invalid binary outcome for {key}")
        pairs.append((_prob(row.get("p_pass"), "p_pass"), int(label)))

    cases = {}
    for ann in annotations or []:
        key = _key(ann)
        if key not in indexed:
            raise ValueError(f"no prediction for annotation {key}")
        if key in cases:
            raise ValueError(f"duplicate annotation for {key}")
        try:
            cases[key] = _case(indexed[key], ann.get("endorsements"))
        except ValueError as exc:
            raise ValueError(f"invalid case {key}: {exc}") from exc
    report = _outcomes(pairs, bins)
    if any(row.get("includes_synthetic_demo") is True for row in rows):
        report["includes_synthetic_demo"] = True
    # Stable ordering also fixes which cases each bootstrap draw selects.
    report["expert"] = _experts([cases[k] for k in sorted(cases)], hc_threshold) if cases else None
    return report
