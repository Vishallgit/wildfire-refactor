"""CPU checks for model structure, shared histories and finite count probabilities."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logit
from scipy.stats import betabinom
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from activity_transformer import ActivityModel
from beta_binomial import bb_logp, distribution
from seasonal_reference import Seasonal


class RegionalModels(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(2)
        torch.manual_seed(20261012)
        self.model = ActivityModel(396, 64, -2.0)
        self.x = torch.randn(3, 24, 396)
        self.calendar = (torch.arange(24) + 10).remainder(12).repeat(3, 1)
        self.target = torch.zeros(3, dtype=torch.long)
        self.static = torch.randn(64)

    def test_parameter_layout_and_seed(self):
        model = self.model
        self.assertEqual(sum(p.numel() for p in model.parameters()), 84515)
        self.assertEqual(model.readout.shape, (4, 48))
        self.assertEqual(model.head[-1].bias.item(), -2.0)
        self.assertEqual(model.lag.weight.shape, (24, 48))
        self.assertEqual(model.calendar.weight.shape, (12, 48))
        self.assertEqual(model.target.weight.shape, (12, 48))
        self.assertEqual(len(model.layers), 2)
        for layer in model.layers:
            self.assertEqual(layer.self_attn.num_heads, 4)
            self.assertEqual(layer.linear1.out_features, 192)
            self.assertEqual(layer.dropout.p, 0.15)
            self.assertTrue(layer.norm_first)
            self.assertTrue(layer.self_attn.batch_first)
        torch.manual_seed(20261012)
        same = ActivityModel(396, 64, -2.0)
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, same.state_dict()[name]), name)

    def test_shared_encoder_receives_latest_months_in_each_history(self):
        projected, lags, lengths = [], [], [[], []]
        self.model.project.register_forward_pre_hook(lambda m, args: projected.append(args[0]))
        self.model.lag.register_forward_pre_hook(lambda m, args: lags.append(args[0].tolist()))
        for i, layer in enumerate(self.model.layers):
            layer.register_forward_pre_hook(lambda m, args, i=i: lengths[i].append(args[0].size(1)))
        self.model.eval()
        with torch.no_grad():
            output = self.model(self.x, self.calendar, self.target, self.static)
        self.assertEqual(output.shape, (3,))
        self.assertEqual(lengths, [[3, 6, 12, 24]] * 2)
        for i, length in enumerate([3, 6, 12, 24]):
            self.assertTrue(torch.equal(projected[i], self.x[:, -length:]))
            self.assertEqual(lags[i], list(range(24 - length, 24)))

    def test_all_parameters_have_finite_gradients(self):
        logits = self.model(self.x, self.calendar, self.target, self.static)
        loss = -bb_logp([0, 1, 32], 32, logits, self.model.kraw).mean()
        self.assertEqual(loss.dtype, torch.float64)
        loss.backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_input_shapes_and_seasonal_baseline(self):
        with self.assertRaises(ValueError):
            self.model(self.x[:, :-1], self.calendar, self.target, self.static)
        with self.assertRaises(ValueError):
            self.model(self.x, self.calendar, self.target, self.static[None])
        seasonal = Seasonal(list(range(12)))
        self.assertEqual(set(seasonal.state_dict()), {"intercepts", "kraw"})
        self.assertEqual(seasonal(torch.tensor([11, 0, 1])).tolist(), [11, 0, 1])
        with self.assertRaises(ValueError):
            Seasonal([0.0] * 11)


class BetaBinomial(unittest.TestCase):
    def test_scipy_likelihood_and_gradients_at_count_boundaries(self):
        for n in (12, 102941):
            for p in (1e-8, 0.01, 0.5, 0.99999999):
                with self.subTest(n=n, p=p):
                    eta = torch.tensor(logit(p), dtype=torch.float64, requires_grad=True)
                    raw = torch.tensor(99.999, dtype=torch.float64, requires_grad=True)
                    counts = np.array([0, n // 2, n])
                    actual = bb_logp(counts, n, eta, raw)
                    expected = betabinom.logpmf(counts, n, p * 100, (1 - p) * 100)
                    np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-6, atol=1e-4)
                    (-actual.mean()).backward()
                    self.assertTrue(torch.isfinite(eta.grad))
                    self.assertTrue(torch.isfinite(raw.grad))

    def test_discrete_central_intervals(self):
        data = distribution(math.log(0.25), 99.999, 12)
        self.assertAlmostEqual(data["pmf_sum"], 1)
        self.assertAlmostEqual(data["mean"], 2.4)
        self.assertAlmostEqual(data["kappa"], 100)
        self.assertEqual(data["median"], int(betabinom.ppf(0.5, 12, 20, 80)))
        for key, tail in (("interval50", 0.25), ("interval80", 0.1), ("interval95", 0.025)):
            expected = [int(betabinom.ppf(q, 12, 20, 80)) for q in (tail, 1 - tail)]
            self.assertEqual(data[key], expected)

    def test_probability_guards_and_invalid_inputs(self):
        self.assertEqual(distribution(-1000, -1000, 10)["p"], 1e-10)
        self.assertEqual(distribution(1000, -1000, 10)["p"], 1 - 1e-10)
        for n in (0, -2, 2.3, True):
            with self.assertRaises(ValueError):
                distribution(0.0, 0.0, n)
        with self.assertRaises(ValueError):
            distribution(float("nan"), 0.0, 4)
        for bad in (-1, 2.5, 11, float("nan")):
            with self.assertRaises(ValueError):
                bb_logp(bad, 10, torch.tensor(0.), torch.tensor(0.))


if __name__ == "__main__":
    unittest.main()
