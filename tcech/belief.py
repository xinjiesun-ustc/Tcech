"""Probability operations from Eqs. (6)-(16). The last axis indexes hypotheses.

All calculations use natural logarithms. Only the last axis of log_conditional
indexes outcomes: 0 = fail, 1 = pass. No observation is passed to forecast().
"""

from dataclasses import dataclass

import torch
from torch import Tensor


def entropy(p: Tensor) -> Tensor:
    """Shannon entropy in nats, with 0 log 0 = 0."""
    return -torch.special.xlogy(p, p).sum(-1)


@dataclass
class Forecast:
    log_weights: Tensor
    log_conditional: Tensor
    log_marginal: Tensor

    @property
    def weights(self) -> Tensor:
        return self.log_weights.exp()

    def information_gain(self) -> Tensor:
        """I(H;Y | history, target), Eq. (10). No observed label required."""
        conditional_entropy = entropy(self.log_conditional.exp())
        gain = entropy(self.log_marginal.exp()) - (self.weights * conditional_entropy).sum(-1)
        return gain.clamp_min(0)  # remove tiny roundoff at exact independence

    def observe(self, outcome: Tensor) -> tuple[Tensor, Tensor]:
        """Return validated weights and the marginal NLL of this verdict."""
        index = outcome[..., None, None].expand(*self.log_conditional.shape[:-1], 1)
        log_likelihood = self.log_conditional.gather(-1, index).squeeze(-1)
        posterior = (self.log_weights + log_likelihood).softmax(-1)
        nll = -self.log_marginal.gather(-1, outcome[..., None]).squeeze(-1)
        return posterior, nll


def forecast(
    scores: Tensor, outcome_logits: Tensor, active: Tensor, temperature: float
) -> Forecast:
    """Normalize over the entire retrieved set. Each row needs an active candidate."""
    log_pi = (scores / temperature).masked_fill(~active, -torch.inf).log_softmax(-1)
    log_p = outcome_logits.log_softmax(-1)
    log_mix = torch.logsumexp(log_pi.unsqueeze(-1) + log_p, dim=-2)
    return Forecast(log_pi, log_p, log_mix)


def carry_prior(
    rho: Tensor, active: Tensor, validated: Tensor, base: Tensor, retention: float
) -> Tensor:
    """Eq. (13). Reassign only the mass on C_t, then mix over the full memory."""
    mass = (rho * active).sum(-1, keepdim=True)
    redistributed = torch.where(active, mass * validated, rho)
    return retention * redistributed + (1 - retention) * base


def display(
    weights: dict[str, float],
    gain: float,
    *,
    k: int,
    high_entropy: float,
    low_gain: float,
    threshold: float,
) -> dict:
    """Display rules are independent of prediction and of the high-confidence metric."""
    import math

    if k < 1 or not 0 <= threshold <= 1 or min(high_entropy, low_gain) < 0:
        raise ValueError("Invalid display thresholds or top-k")
    ranked = sorted(weights, key=lambda h: (-weights[h], h))
    ambiguity = -sum(p * math.log(p) for p in weights.values() if p > 0)
    retained = None
    if ambiguity >= high_entropy and gain <= low_gain:
        retained = [h for h in ranked if weights[h] >= threshold]
    return {"top_k": ranked[:k], "retained": retained, "ambiguity": ambiguity}
