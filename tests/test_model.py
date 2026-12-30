"""Numerical identities and causal checks for the probability and model layers."""

import math
import unittest

import torch
from torch.testing import assert_close

from tcech.belief import carry_prior, entropy, forecast
from tcech.model import TCECH, VARIANTS, ModelConfig


class BeliefTests(unittest.TestCase):
    def test_expected_gain_is_probability_weighted_entropy_reduction(self):
        prior = torch.tensor([0.9, 0.1], dtype=torch.float64)
        likelihood = torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=torch.float64)
        pred = forecast(prior.log(), likelihood.log(), torch.tensor([True, True]), 1.0)
        self.assertAlmostEqual(pred.log_marginal[1].exp().item(), 0.18)

        fail, nll_fail = pred.observe(torch.tensor(0))
        passed, nll_pass = pred.observe(torch.tensor(1))
        self.assertAlmostEqual(nll_fail.item(), -math.log(0.82))
        self.assertAlmostEqual(nll_pass.item(), -math.log(0.18))
        self.assertAlmostEqual((fail[0] / fail[1]).item(), 9.0 * 0.9 / 0.1)
        self.assertAlmostEqual((passed[0] / passed[1]).item(), 9.0 * 0.1 / 0.9)

        # The surprising pass makes both hypotheses equally plausible.
        delta_fail = entropy(prior) - entropy(fail)
        delta_pass = entropy(prior) - entropy(passed)
        self.assertLess(delta_pass.item(), 0)
        self.assertGreater(pred.information_gain().item(), 0)
        assert_close(pred.information_gain(), 0.82 * delta_fail + 0.18 * delta_pass)

    def test_inactive_hypothesis_cannot_influence_marginal_or_gain(self):
        scores = torch.tensor([[0.0, 1000.0, 2 * math.log(3)]], dtype=torch.float64)
        likelihood = torch.tensor([[[0.4, 0.6], [0.99, 0.01], [0.4, 0.6]]], dtype=torch.float64)
        mask = torch.tensor([[True, False, True]])
        pred = forecast(scores, likelihood.log(), mask, temperature=2.0)
        assert_close(pred.weights, scores.new_tensor([[0.25, 0.0, 0.75]]))
        assert_close(pred.log_marginal.exp(), scores.new_tensor([[0.4, 0.6]]))
        self.assertAlmostEqual(pred.information_gain().item(), 0.0)
        posterior, _ = pred.observe(torch.tensor([1]))
        assert_close(posterior, pred.weights)
        self.assertTrue(torch.isfinite(entropy(pred.weights)).all())

    def test_eq13_reassigns_only_active_mass_before_mixing(self):
        rho = torch.tensor([[0.10, 0.20, 0.25, 0.45]])
        active = torch.tensor([[False, True, False, True]])
        validated = torch.tensor([[0.0, 0.2, 0.0, 0.8]])
        base = torch.tensor([0.4, 0.3, 0.2, 0.1])
        # Candidates together retain 0.65 before mixing with the base distribution.
        reassigned = torch.tensor([[0.10, 0.13, 0.25, 0.52]])
        for retention in (0.0, 0.7, 1.0):
            with self.subTest(retention=retention):
                result = carry_prior(rho, active, validated, base, retention)
                assert_close(result, retention * reassigned + (1 - retention) * base)
                assert_close(result.sum(-1), torch.ones(1))


def make_model(variant="full"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        cfg = ModelConfig(hidden=8, heads=2, layers=1, dropout=0.0, variant=variant)
        return TCECH(cfg, input_size=2, n_problems=4, memory_vectors=torch.eye(3)).eval()


def batch():
    # At step j the verdict belongs to the target problem, one submission ahead.
    return {
        "features": torch.tensor(
            [[[1.0, 0.0], [0.0, 2.0], [3.0, 1.0]], [[1.0, 1.0], [2.0, 0.0], [0.0, 0.0]]]
        ),
        "problem": torch.tensor([[1, 1, 2], [3, 4, 0]]),
        "observed": torch.tensor([[0, 0, 1], [1, 0, 0]]),
        "target_problem": torch.tensor([[1, 2, 3], [4, 4, 0]]),
        "candidates": torch.tensor(
            [[[1, 1, 0], [1, 1, 1], [0, 1, 1]], [[1, 0, 1], [1, 1, 0], [0, 0, 0]]],
            dtype=torch.bool,
        ),
        "verdict": torch.tensor([[0, 1, 1], [0, 1, -1]]),
    }


class ModelTests(unittest.TestCase):
    def test_verdict_updates_only_the_next_temporal_prior(self):
        model = make_model()
        data = batch()
        first = model(**data)
        # Vary only the first update to isolate prior carry from the history encoder.
        data["verdict"][0, 0] = 1
        second = model(**data)
        assert_close(first["prior"][0, 0], second["prior"][0, 0])
        assert_close(first["conditional"][0], second["conditional"][0])
        cfg = model.cfg

        def next_rho(result, verdict):
            p = result["conditional"][0, 0]
            weights = result["prior"][0, 0] * (p if verdict else 1 - p)
            post = weights / weights.sum()
            assert_close(result["posterior"][0, 0], post)
            # Initial retrieval covers slots 0 and 1. All three are active next.
            redistributed = model.base.clone()
            redistributed[:2] = model.base[:2].sum() * post[:2]
            return cfg.retention * redistributed + (1 - cfg.retention) * model.base

        ratio = (next_rho(second, 1) + cfg.epsilon) / (next_rho(first, 0) + cfg.epsilon)
        expected = first["prior"][0, 1] * ratio.pow(cfg.gamma / cfg.temperature)
        assert_close(second["prior"][0, 1], expected / expected.sum())

    def test_forecast_cannot_see_verdict_future_events_or_other_learner(self):
        model = make_model()
        data = batch()
        original = model(**data)
        data["verdict"][0, 1:] = torch.tensor([0, 0])
        data["observed"][0, 2] = 0
        data["features"][0, 2] = torch.tensor([-90.0, 8.0])
        data["target_problem"][0, 2] = 4
        data["candidates"][0, 2] = torch.tensor([True, False, True])
        changed = model(**data)
        for field in ("prior", "p_pass", "conditional", "expected_gain"):
            assert_close(changed[field][0, :2], original[field][0, :2])
        assert_close(changed["posterior"][0, 0], original["posterior"][0, 0])
        for field in ("prior", "posterior", "p_pass", "nll"):
            assert_close(changed[field][1], original[field][1])

    def test_known_target_problem_is_available_to_predictor(self):
        model = make_model()
        d = model.cfg.hidden
        # Isolate one target-embedding coordinate to avoid a chance comparison.
        with torch.no_grad():
            for p in model.predictor.parameters():
                p.zero_()
            model.predictor[0].weight[0, 2 * d] = 1
            model.predictor[-1].weight[1, 0] = 1
            model.problem.weight[3, 0] = -1
            model.problem.weight[4, 0] = 1
        data = batch()
        first = model(**data)
        data["target_problem"][0, -1] = 4
        second = model(**data)
        assert_close(first["prior"][0], second["prior"][0])
        assert_close(first["p_pass"][0, :-1], second["p_pass"][0, :-1])
        self.assertLess(first["p_pass"][0, -1].item(), 0.5)
        self.assertGreater(second["p_pass"][0, -1].item(), 0.5)

    def test_padding_and_unknown_last_verdict_are_excluded_from_loss(self):
        model = make_model()
        data = batch()
        data["verdict"][0, -1] = -1
        result = model(**data)
        standalone = model(**{key: tensor[1:, :2] for key, tensor in data.items()})
        for name in ("prior", "posterior", "p_pass", "nll"):
            assert_close(result[name][1, :2], standalone[name][0], atol=1e-6, rtol=1e-5)
        self.assertEqual(result["known"].tolist(), [[True, True, False], [True, True, False]])
        assert_close(result["posterior"][0, -1], result["prior"][0, -1])
        assert_close(result["nll"][:, -1], torch.zeros(2))
        assert_close(result["loss"], result["nll"][:, :2].mean())
        # The withheld step is a real forecast. Its candidate mask must still apply.
        self.assertEqual(result["prior"][0, -1, 0].item(), 0.0)

    def test_reject_interior_padding_and_missing_interior_verdict(self):
        model = make_model()
        for field, value in (("candidates", False), ("verdict", -1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                data = batch()
                data[field][0, 1] = value
                model(**data)

    def test_all_variants_have_finite_gradients_and_correct_marginal(self):
        data = batch()
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = make_model(variant).train()
                result = model(**data)
                assert_close(result["p_pass"], (result["prior"] * result["conditional"]).sum(-1))
                known = result["known"]
                p = result["p_pass"][known]
                likelihood = torch.where(data["verdict"][known] == 1, p, 1 - p)
                assert_close(result["loss"], -likelihood.log().mean())
                result["loss"].backward()
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        self.assertTrue(torch.isfinite(param.grad).all(), name)
                self.assertGreater(model.predictor[-1].weight.grad.norm().item(), 0)
                self.assertGreater(model.encoder.layers[0].linear1.weight.grad.norm().item(), 0)
                if variant == "id_only":
                    self.assertGreater(model.slots.grad.norm().item(), 0)
                else:
                    self.assertGreater(model.semantic.weight.grad.norm().item(), 0)

    def test_variants_remove_the_intended_information(self):
        for variant in ("no_validation", "no_process", "id_only"):
            with self.subTest(variant=variant):
                model = make_model(variant)
                data = batch()
                first = model(**data)
                if variant == "no_validation":
                    assert_close(first["prior"], first["posterior"])
                    assert_close(first["observed_reduction"], torch.zeros_like(first["p_pass"]))
                    # Change only the validation signal, keeping history fixed.
                    data["verdict"][0, 0] = 1
                elif variant == "no_process":
                    data["features"] = 10 - data["features"]
                else:
                    model.memory.zero_()
                second = model(**data)
                assert_close(second["prior"], first["prior"])
                assert_close(second["p_pass"], first["p_pass"])


if __name__ == "__main__":
    unittest.main()
