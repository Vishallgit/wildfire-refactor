"""Synthetic checks for the regional graph, production Transformer and sampling."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from block_graph import BlockGraph, DIRECTIONS
from sampling import corrected_loss, probabilities
from spatial_transformer import BlockFireModel, GROUPS, predict_with_flags, tensor_batch


class Neighbourhood(unittest.TestCase):
    def test_regional_boundaries_and_order(self):
        ids = np.array([2, 2250, 2249, 1, 0, 2251, 3])
        graph = BlockGraph(ids)
        np.testing.assert_array_equal(graph.owner, [0, 0, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(graph.cores[0], [0, 1, 3, 4, 5, 6])
        # The end of one row and the beginning of the next are far apart.
        self.assertEqual(graph.neighbours[2].tolist(), [2] + [-1] * 8)
        np.testing.assert_array_equal(graph.neighbours[:, 0], np.arange(len(ids)))
        np.testing.assert_array_equal(graph.edges[:, 0], 0)
        east = DIRECTIONS.index((0, 1))
        self.assertEqual(graph.neighbours[4, east], 3)
        dx, dy, distance, dr, dc = graph.edges[4, east]
        self.assertAlmostEqual(float(dx), 0.535, places=2)
        self.assertEqual((dy, distance, dr, dc), (0, dx, 0, 1))
        ctx = graph.context([4, 1])
        np.testing.assert_array_equal(ctx["indices"], [0, 1, 3, 4, 5])
        np.testing.assert_array_equal(ctx["indices"][ctx["core_local"]], [4, 1])
        self.assertEqual(ctx["neighbours"][0, east], -1)

    def test_invalid_indices(self):
        for ids in ([], [2, 2], [-1], [1.5]):
            with self.assertRaises(ValueError):
                BlockGraph(ids)
        with self.assertRaises(ValueError):
            BlockGraph([8]).context([8])

    def test_sampling_and_unbiased_loss(self):
        q = probabilities([[3, 1, 0], [2, 2, 0]], [[0, 1, 0], [0, 0, 0]])
        np.testing.assert_array_equal(q, [[0.5625, 0.4375, 0], [0.5, 0.5, 0]])
        z = torch.tensor([0.6, -0.4, 0.1, 0.9, 1.0])
        labels = torch.tensor([0, 0, 0, -1, 1])
        mask = labels >= 0
        expected = F.binary_cross_entropy_with_logits(z[mask], labels[mask].float())
        actual = sum(prob * corrected_loss(z[s], labels[s], mask[s], 4, prob)
                     for prob, s in zip(q[0, :2], (slice(4), slice(4, 5))))
        torch.testing.assert_close(actual, expected)
        with self.assertRaises(ValueError):
            corrected_loss(z, labels, ~mask, 4, 0.2)
        with self.assertRaises(ValueError):
            probabilities([0, 0], [0, 0])


class RegionalNetwork(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(2)
        torch.manual_seed(20261011)
        self.model = BlockFireModel([28, 11, 5])
        self.graph = BlockGraph([2, 3, 4, 5, 6])
        n = self.graph.N
        shape = n, 24, 16, 22
        member = torch.zeros(n, 16, dtype=torch.bool)
        member[:, 0] = True
        member[0, :3] = True
        valid = torch.zeros(*shape, dtype=torch.bool)
        valid[0, :, :3] = True
        self.batch = dict(
            absolute=torch.randn(*shape), anomaly=torch.randn(*shape), valid=valid,
            member=member, calendar=torch.arange(24) % 12, target=torch.tensor(11),
            numeric=torch.randn(n, 16, 10), numeric_valid=torch.zeros(n, 16, 10, dtype=torch.bool),
            categories=torch.zeros(n, 16, 3, dtype=torch.long), positions=torch.randn(n, 16, 2),
        )
        self.nb = torch.from_numpy(self.graph.neighbours)
        self.edge = torch.from_numpy(self.graph.edges)

    def test_production_configuration_and_backprop(self):
        self.assertEqual(sorted(sum(GROUPS.values(), [])), list(range(22)))
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 3_760_207)
        self.assertEqual(len(self.model.state_dict()), 148)
        self.assertEqual(self.model.views, (3, 6, 12, 24))
        z, tr = self.model(self.batch, self.nb, self.edge, trace=True)
        self.assertEqual(z.shape, (5,))
        self.assertEqual(z.dtype, torch.float32)
        self.assertEqual(tr["branch"].shape, (7, 4, 192))
        torch.testing.assert_close(tr["fusion_weights"].sum(1), torch.ones(7))
        z.square().mean().backward()
        for name, param in self.model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    @torch.no_grad()
    def test_missing_evidence_and_padding(self):
        self.model.eval()
        flags = predict_with_flags(self.model, self.batch, self.nb, self.edge)
        self.assertEqual(flags["no_local_evidence"].tolist(), [False, True, True, True, True])
        self.assertEqual(flags["any_input_evidence_within_two_hops"].tolist(),
                         [True, True, True, False, False])
        self.batch["absolute"][~self.batch["valid"]] = torch.nan
        self.batch["numeric"].fill_(torch.nan)
        self.batch["categories"][~self.batch["member"]] = 999
        actual = self.model(self.batch, self.nb, self.edge)
        torch.testing.assert_close(actual, flags["logits"])

    @torch.no_grad()
    def test_core_scores_match_whole_region(self):
        self.model.eval()
        full = self.model(self.batch, self.nb, self.edge)
        c = self.graph.context([1, 0])
        b = {k: v if k in ("calendar", "target") else v[c["indices"]]
             for k, v in self.batch.items()}
        sub = self.model(tensor_batch(b, "cpu"), torch.from_numpy(c["neighbours"]),
                         torch.from_numpy(c["edges"]))
        torch.testing.assert_close(sub[c["core_local"]], full[[1, 0]])


if __name__ == "__main__":
    unittest.main()
