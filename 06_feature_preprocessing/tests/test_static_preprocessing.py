"""Check the Step 6 static spatial features against direct regional calculations."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from static_preprocessing import StaticFit, transform_static


NAMES = ["vegetation", "iwashashi", "pyroregion"]


def sample(n=1):
    return dict(member_mask=np.ones((n, 16), bool),
                numeric_static=np.zeros((n, 16, 9), np.float64),
                numeric_valid=np.ones((n, 16, 9), bool),
                categorical_static=np.zeros((n, 16, 3), np.int64),
                categorical_valid=np.ones((n, 16, 3), bool))


class StaticTests(unittest.TestCase):
    def test_multiple_batches_match_regional_population_reference(self):
        rng = np.random.default_rng(94)
        data = sample(7)
        data["numeric_static"] = rng.uniform(-10, 10, (7, 16, 9))
        data["numeric_static"][..., -1] *= 80
        data["numeric_valid"] = rng.random((7, 16, 9)) > 0.1
        data["numeric_static"][~data["numeric_valid"]] = np.nan
        data["member_mask"] = rng.random((7, 16)) > 0.2
        data["numeric_static"][~data["member_mask"]] = np.nan
        data["categorical_static"] = rng.integers(-7, 19, (7, 16, 3))
        data["categorical_valid"] = rng.random((7, 16, 3)) > 0.2
        fitter = StaticFit(NAMES)
        for a, b in [(0, 1), (1, 3), (3, 7)]:
            fitter.add({k: v[a:b] for k, v in data.items()})
        mu, sd, vocab = fitter.finish()

        ok = data["numeric_valid"] & data["member_mask"][..., None]
        x = data["numeric_static"]
        radians = np.deg2rad(x[..., -1][ok[..., -1]] % 360)
        columns = [x[..., j][ok[..., j]] for j in range(8)] + [np.sin(radians), np.cos(radians)]
        np.testing.assert_array_equal(mu, np.array([a.mean() for a in columns], np.float32))
        np.testing.assert_array_equal(sd, np.array([a.std() for a in columns], np.float32))
        self.assertEqual(mu.dtype, np.float32)
        self.assertEqual(sd.dtype, np.float32)
        for j, name in enumerate(NAMES):
            valid = data["member_mask"] & data["categorical_valid"][..., j]
            self.assertEqual(vocab[name], sorted(set(data["categorical_static"][..., j][valid])))
        self.assertEqual(json.loads(json.dumps(vocab)), vocab)

    def test_scale_floor_and_sparse_observations(self):
        data = sample()
        data["numeric_static"][..., 0] = -8500
        data["numeric_static"][..., 1] = 0.5
        data["numeric_valid"][..., 1] = False
        data["numeric_valid"][0, 0, 1] = True
        fitter = StaticFit(NAMES)
        fitter.add(data)
        mean, scale, vocab = fitter.finish()
        np.testing.assert_allclose(scale, [0.0085] + [1e-6] * 9)
        self.assertEqual(mean[1], 0.5)
        result = transform_static(data, mean, scale, vocab, NAMES)
        self.assertTrue(np.all(result["numeric"] == 0))
        self.assertTrue(result["numeric_valid"][0, 0, 1])
        self.assertFalse(result["numeric_valid"][0, 1, 1])

    def test_aspect_and_slot_encoding(self):
        data = sample()
        data["numeric_static"][..., 6:8] = [-0.7, 0.2]
        data["numeric_static"][0, :4, 8] = [-90, 0, 90, 450]
        data["numeric_valid"][0, 4, 8] = False
        data["member_mask"][0, 5] = False
        out = transform_static(data, np.zeros(10), np.ones(10), dict.fromkeys(NAMES, []), NAMES)
        np.testing.assert_allclose(out["numeric"][0, 0, 6:8], [-0.7, 0.2])
        np.testing.assert_allclose(out["numeric"][0, :4, 8:], [[-1, 0], [0, 1], [1, 0], [1, 0]],
                                   atol=1e-6)
        self.assertFalse(out["numeric_valid"][0, 4, 8:].any())
        self.assertFalse(out["numeric_valid"][0, 5].any())
        self.assertFalse(out["numeric"][0, 4, 8:].any())
        self.assertEqual(out["numeric"].dtype, np.float32)
        self.assertEqual(out["positions"].dtype, np.float32)
        np.testing.assert_allclose(out["positions"][0, [0, 1, 4, 15]],
                                   [[-1, -1], [-1, -1/3], [-1/3, -1], [1, 1]])

    def test_category_vocabulary_missing_unseen_and_masked(self):
        data = sample()
        data["categorical_static"][0, :5, 0] = [12, 7, 12, 90, -1]
        data["member_mask"][0, 3] = False
        data["categorical_valid"][..., 1] = False
        data["categorical_valid"][0, 4, 0] = False
        fitter = StaticFit(NAMES)
        fitter.add(data)
        mean, scale, vocab = fitter.finish()
        self.assertEqual(vocab, dict(vegetation=[0, 7, 12], iwashashi=[], pyroregion=[0]))
        data["categorical_valid"][0, 1, 1] = True
        data["categorical_static"][0, 5:9, 0] = [-5, 4, 99, 0]
        out = transform_static(data, mean, scale, vocab, NAMES)
        self.assertEqual(out["categories"].dtype, np.int64)
        np.testing.assert_array_equal(out["categories"][0, :9, 0], [4, 3, 4, 0, 0, 1, 1, 1, 2])
        np.testing.assert_array_equal(out["categories"][0, :2, 1], [0, 1])
        self.assertTrue(np.all(out["categories"][0, 3] == 0))

    def test_bad_statistics_masks_or_codes_rejected(self):
        data = sample()
        fitter = StaticFit(NAMES)
        data["numeric_valid"][..., 0] = False
        fitter.add(data)
        with self.assertRaisesRegex(ValueError, "No valid"):
            fitter.finish()
        data["numeric_static"][0, 0, 4] = np.inf
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            fitter.add(data)
        data = sample()
        with self.assertRaisesRegex(ValueError, "statistics"):
            transform_static(data, np.zeros(10), np.zeros(10), dict.fromkeys(NAMES, []), NAMES)
        with self.assertRaisesRegex(ValueError, "sorted"):
            transform_static(data, np.zeros(10), np.ones(10), dict.fromkeys(NAMES, [2, 1]), NAMES)
        data["categorical_valid"] = np.ones((1, 16, 1), bool)
        with self.assertRaisesRegex(ValueError, "mask"):
            fitter.add(data)


if __name__ == "__main__":
    unittest.main()
