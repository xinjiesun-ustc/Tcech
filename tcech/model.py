"""Trainable process encoder, competing inference and shared outcome predictor."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .belief import carry_prior, entropy, forecast

VARIANTS = ("full", "no_process", "no_validation", "id_only")


@dataclass(frozen=True)
class ModelConfig:
    hidden: int = 64
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1
    temperature: float = 1.0
    eta: float = 1.0
    gamma: float = 1.0
    retention: float = 0.8
    decay: float = 0.05
    epsilon: float = 1e-8
    variant: str = "full"

    def __post_init__(self):
        if min(self.hidden, self.heads, self.layers) < 1 or self.hidden % self.heads:
            raise ValueError("hidden must be divisible by heads, and dimensions positive")
        if self.variant not in VARIANTS:
            raise ValueError(f"Choose a variant in {VARIANTS}")
        if not all(math.isfinite(v) for v in vars(self).values() if isinstance(v, float)):
            raise ValueError("Non-finite hyperparameter")
        if not 0 <= self.retention <= 1 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid retention or dropout")
        if min(self.temperature, self.epsilon) <= 0 or min(self.decay, self.eta, self.gamma) < 0:
            raise ValueError("Check the temperature, evidence and prior parameters")


def positions(n: int, width: int, like: Tensor) -> Tensor:
    """Deterministic, unbounded sinusoidal positions, independent of other learners."""
    time = torch.arange(n, device=like.device, dtype=like.dtype)
    frequency = torch.arange(0, width, 2, device=like.device, dtype=like.dtype)
    angle = time[:, None] * torch.exp(-math.log(10000) * frequency / width)
    return torch.stack([angle.sin(), angle.cos()], -1).flatten(1)[:, :width]


class TCECH(nn.Module):
    """Right-padded batches. Inputs at index j describe submission j, targets j+1."""

    def __init__(
        self,
        cfg: ModelConfig,
        input_size: int,
        n_problems: int,
        memory_vectors: Tensor,
        base: Tensor | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden
        m, embedding_dim = memory_vectors.shape
        if not m or not embedding_dim or not torch.isfinite(memory_vectors).all():
            raise ValueError("Expected a non-empty finite memory")
        self.register_buffer("memory", memory_vectors.detach().float().clone())
        if base is None:
            base = torch.full((m,), 1.0 / m)
        if (
            base.shape != (m,)
            or not torch.isfinite(base).all()
            or (base < 0).any()
            or base.sum() <= 0
        ):
            raise ValueError("Invalid base distribution")
        self.register_buffer("base", (base / base.sum()).float().detach().clone())
        # Index zero is the held-out problem fallback. It receives no fitted ID effect.
        self.problem = nn.Embedding(n_problems + 1, d, padding_idx=0)
        self.outcome = nn.Embedding(2, d)
        self.process = nn.Sequential(nn.Linear(input_size, d), nn.GELU(), nn.LayerNorm(d))
        layer = nn.TransformerEncoderLayer(
            d, cfg.heads, 4 * d, cfg.dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, cfg.layers, norm=nn.LayerNorm(d), enable_nested_tensor=False
        )
        self.semantic = nn.Linear(embedding_dim, d, bias=False)
        if cfg.variant == "id_only":
            self.slots = nn.Parameter(torch.randn(m, d))
        self.wh = nn.Linear(d, d, bias=False)
        self.wr = nn.Linear(d, d, bias=False)
        self.reliability = nn.Linear(d, 1)
        self.predictor = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2))

    def encode(self, features: Tensor, problem: Tensor, observed: Tensor):
        """Eqs. (2), (4), (5). Each event is one traceable composite evidence unit."""
        cfg = self.cfg
        steps = features.shape[1]
        if not steps:
            raise ValueError("An observed interaction is required")
        x = self.problem(problem) + self.outcome(observed)
        v = self.process(features)
        if cfg.variant != "no_process":
            x = x + v
        time = torch.arange(steps, device=x.device)
        age = time[:, None] - time[None, :]
        future = age < 0
        # Right padding lies strictly in the future of every real query.
        states = self.encoder(x + positions(steps, cfg.hidden, x), mask=future)
        q = F.normalize(
            self.slots if cfg.variant == "id_only" else self.semantic(self.memory), dim=-1
        )
        local = self.wh(states) @ q.T
        if cfg.variant != "no_process":
            # Reference choice for alpha: normalized reliability with exponential aging.
            # Shape [batch, query time, evidence time] has no hypothesis dimension.
            log_rel = F.logsigmoid(self.reliability(v).transpose(1, 2))
            alpha = (log_rel - cfg.decay * age).masked_fill(future, -torch.inf).softmax(-1)
            signed = torch.tanh(self.wr(v) @ q.T)
            local = local + cfg.eta * (alpha @ signed)
        return states, q, local

    def forward(
        self,
        features: Tensor,
        problem: Tensor,
        observed: Tensor,
        target_problem: Tensor,
        candidates: Tensor,
        verdict: Tensor,
    ) -> dict[str, Tensor]:
        """Run Algorithm 1. A verdict of -1 marks an unobserved final step or padding.

        The verdict is accessed only after constructing each forecast. Gradients
        flow through prior propagation between steps of the same trajectory.
        """
        batch, steps, m = candidates.shape
        valid = candidates.any(-1)
        if candidates.dtype != torch.bool or m != len(self.base) or not valid[:, 0].all():
            raise ValueError("Each trajectory needs a nonempty initial candidate set")
        if ((~valid[:, :-1]) & valid[:, 1:]).any():
            raise ValueError("Only right padding is supported")
        if ((verdict < -1) | (verdict > 1)).any() or ((verdict[:, :-1] < 0) & valid[:, 1:]).any():
            raise ValueError("Missing or invalid verdict before the end of the trajectory")
        states, q, local = self.encode(features, problem, observed)
        cfg = self.cfg
        target = self.problem(target_problem)
        rho = self.base.expand(batch, -1)
        collected = []
        for j in range(steps):
            # Dummy all-active rows keep padding finite. They are excluded from loss and transfer.
            active = candidates[:, j] | ~valid[:, j, None]
            scores = local[:, j] + cfg.gamma * (rho + cfg.epsilon).log()
            hidden = states[:, j, None].expand(-1, m, -1)
            condition = torch.cat(
                (hidden, q.expand(batch, -1, -1), target[:, j, None].expand(-1, m, -1)), dim=-1
            )
            pred = forecast(scores, self.predictor(condition), active, cfg.temperature)
            # Only now reveal y_(t+1). This conditional prediction never sees the next code.
            y = verdict[:, j]
            known = valid[:, j] & (y >= 0)
            post, nll = pred.observe(y.clamp_min(0))
            before = pred.weights
            if cfg.variant == "no_validation":
                post = before
            else:
                post = torch.where(known[:, None], post, before)
                new_prior = carry_prior(rho, active, post, self.base, cfg.retention)
                rho = torch.where(known[:, None], new_prior, rho)
            with torch.no_grad():
                diagnostics = {
                    "prior": before.detach(),
                    "posterior": post.detach(),
                    "conditional": pred.log_conditional[..., 1].exp(),
                    "p_pass": pred.log_marginal[:, 1].exp(),
                    "expected_gain": pred.information_gain(),
                    "observed_reduction": entropy(before) - entropy(post),
                }
            collected.append(dict(diagnostics, nll=nll.masked_fill(~known, 0)))
        result = {k: torch.stack([step[k] for step in collected], dim=1) for k in collected[0]}
        result["known"] = valid & (verdict >= 0)
        result["loss"] = result["nll"].sum() / result["known"].sum().clamp_min(1)
        return result
