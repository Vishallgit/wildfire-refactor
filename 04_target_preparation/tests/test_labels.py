"""Synthetic observations for target decoding, fragment labels and slot masks."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from labels import aggregate, decode


class DecodeTests(unittest.TestCase):
    def test_masked_and_nonfinite_values_stay_unknown(self):
        data = np.ma.array(
            [[-1, 0, 1, -9999], [np.nan, np.inf, -np.inf, 1]],
            mask=[[False, False, False, True], [False, False, False, True]],
        )
        before = data.copy()
        result = decode(data)
        self.assertEqual(result.dtype, np.int8)
        self.assertEqual(result.shape, data.shape)
        np.testing.assert_array_equal(result, [[-1, 0, 1, -1], [-1, -1, -1, -1]])
        np.testing.assert_array_equal(data.data, before.data)
        np.testing.assert_array_equal(data.mask, before.mask)

    def test_all_masked_tiles_scalar_and_empty_inputs(self):
        tile = np.ma.masked_all((3, 2), dtype=np.int16)
        np.testing.assert_array_equal(decode(tile), np.full((3, 2), -1, dtype=np.int8))
        for raw in (np.array(1), np.empty((2, 0, 4)), np.zeros((2, 3, 1), dtype=np.uint8)):
            result = decode(raw)
            self.assertEqual(result.shape, raw.shape)
            self.assertEqual(result.dtype, np.int8)
            np.testing.assert_array_equal(result, raw)

    def test_validation_precedes_casting(self):
        for bad in (-128, -2, 0.5, 1.000001, 2, 255, 256, 257):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                decode(np.array([0, bad, 1]))
        with self.assertRaises(ValueError):
            decode(np.array(["0", "1"]))


class AggregateTests(unittest.TestCase):
    def test_partial_and_complete_labels(self):
        # Five fragments sharing the same three eligible slots. Padding is
        # deliberately invalid and cannot contribute to counts or labels.
        members = np.zeros((5, 16), dtype=bool)
        members[:, [0, 7, 15]] = True
        slots = np.full((5, 16), -128, dtype=np.int8)
        slots[:, [0, 7, 15]] = [
            [0, 0, 0], [0, 1, 1], [-1, 0, 1], [0, -1, 0], [-1, -1, -1],
        ]
        result = aggregate(slots, members)
        expected = {
            "eligible_count": (np.uint8, [3, 3, 3, 3, 3]),
            "observed_count": (np.uint8, [3, 3, 2, 2, 0]),
            "burned_count": (np.uint8, [0, 2, 1, 0, 0]),
            "unknown_count": (np.uint8, [0, 0, 1, 1, 3]),
            "membership_mask": (np.uint16, [0x8081] * 5),
            "observed_mask": (np.uint16, [0x8081, 0x8081, 0x8080, 0x8001, 0]),
            "burned_mask": (np.uint16, [0, 0x8080, 0x8000, 0, 0]),
            "strict_label": (np.int8, [0, 1, 1, -1, -1]),
            "complete_observation_loss_mask": (np.bool_, [True, True, False, False, False]),
        }
        self.assertEqual(set(result), set(expected))
        for key, (dtype, values) in expected.items():
            with self.subTest(key=key):
                self.assertEqual(result[key].dtype, dtype)
                self.assertEqual(result[key].shape, (5,))
                np.testing.assert_array_equal(result[key], values)

    def test_every_slot_and_full_block(self):
        members = np.ones((17, 16), dtype=bool)
        slots = np.vstack((np.eye(16, dtype=np.int8), np.ones(16, dtype=np.int8)))
        result = aggregate(slots, members)
        np.testing.assert_array_equal(result["burned_mask"], [1 << i for i in range(16)] + [65535])
        np.testing.assert_array_equal(result["observed_mask"], [65535] * 17)
        np.testing.assert_array_equal(result["burned_count"], [1] * 16 + [16])
        np.testing.assert_array_equal(result["strict_label"], [1] * 17)

    def test_padding_cannot_create_fire_or_hide_unknown_members(self):
        slots = np.ones((2, 16), dtype=np.int8)
        members = np.zeros_like(slots, dtype=bool)
        members[:, 4] = True
        slots[:, 4] = [0, -1]
        result = aggregate(slots, members)
        np.testing.assert_array_equal(result["strict_label"], [0, -1])
        np.testing.assert_array_equal(result["burned_count"], [0, 0])
        np.testing.assert_array_equal(result["observed_mask"], [16, 0])

    def test_noncontiguous_batch_masks_and_counts_agree(self):
        rng = np.random.default_rng(73)
        slots = rng.integers(-1, 2, size=(16, 255), dtype=np.int8).T
        members = (rng.random((16, 255)) > 0.35).T
        members[:, 2] = True
        before = slots.copy()
        result = aggregate(slots, members)
        np.testing.assert_array_equal(slots, before)
        for prefix, count, flags in (
            ("membership", "eligible", members),
            ("observed", "observed", members & (slots != -1)),
            ("burned", "burned", members & (slots == 1)),
        ):
            words = result[prefix + "_mask"]
            bits = [(int(v)).bit_count() for v in words]
            np.testing.assert_array_equal(bits, result[count + "_count"])
            np.testing.assert_array_equal((words[:, None] >> np.arange(16)) & 1, flags)
        np.testing.assert_array_equal(result["unknown_count"], (members & (slots == -1)).sum(axis=1))

    def test_invalid_member_codes_and_empty_fragments_fail(self):
        slots = np.zeros((2, 16), dtype=np.int8)
        members = np.ones_like(slots, dtype=bool)
        for bad in (-128, -2, 2, 127):
            slots[1, 15] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                aggregate(slots, members)
        slots[1, 15] = 0
        members[1] = False
        with self.assertRaises(ValueError):
            aggregate(slots, members)

    def test_malformed_shapes_and_types_fail(self):
        slots = np.zeros((2, 16), dtype=np.int8)
        members = np.ones_like(slots, dtype=bool)
        for cells, mask in (
            (slots[0], members[0]), (slots[:, :15], members[:, :15]),
            (slots, members[:1]), (slots.astype(float), members),
            (slots, members.astype(np.uint8)), (np.ma.masked_all_like(slots), members),
        ):
            with self.subTest(shape=cells.shape, dtype=cells.dtype), self.assertRaises(ValueError):
                aggregate(cells, mask)

    def test_empty_batch_has_no_rows(self):
        result = aggregate(np.empty((0, 16), dtype=np.int8), np.empty((0, 16), dtype=bool))
        for values in result.values():
            self.assertEqual(values.shape, (0,))


if __name__ == "__main__":
    unittest.main()
