"""Step 11 national counts, weighted recall and release integrity."""

import csv
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics as m


class RecallTests(unittest.TestCase):
    def test_block_membership_across_rows_and_fragments(self):
        # Several regional cells in the same 4 x 4 block count as one fire.
        ids = np.array([0, 3, 4, 8999, 9000, 27003, 36000, 61199999])
        np.testing.assert_array_equal(m.parent_blocks(ids), [0, 1, 2249, 2250, 3824999])
        self.assertEqual(m.parent_blocks(ids[:0]).size, 0)

    def test_score_and_per_location_bits(self):
        pred = np.array([0, 2])
        obs = np.array([0, 1, 2250 * 4, 2250 * 8])
        rows, flags = m.score(202510, "blocks", pred, obs)
        np.testing.assert_array_equal(flags, [63, 62, 56, 0])
        self.assertEqual([r["distance_km"] for r in rows], [0, 5, 8, 10, 12, 15])
        self.assertEqual([r["matched"] for r in rows], [1, 2, 2, 3, 3, 3])
        self.assertEqual(
            rows[3],
            {
                "year": 2025,
                "month": 10,
                "scale": "blocks",
                "distance_km": 10,
                "predicted": 2,
                "observed": 4,
                "matched": 3,
                "missed": 1,
                "recall_pct": 75,
            },
        )
        with (
            patch.object(m, "match", return_value=np.array([1], dtype=np.uint8)),
            self.assertRaisesRegex(ValueError, "decrease"),
        ):
            m.score(202510, "blocks", pred, obs[:1])

    def test_undefined_recall_and_zero_recall_in_csv(self):
        no_burn, _ = m.score(202801, "cells", [0], [])
        no_alert, _ = m.score(202802, "cells", [], [7, 8])
        self.assertTrue(all(r["recall_pct"] is None for r in no_burn))
        self.assertTrue(
            all(r["recall_pct"] == 0 and r["missed"] == 2 for r in no_alert)
        )
        self.assertTrue(all(r["recall_pct"] is None for r in m.pool(no_burn)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.csv"
            m.export_csv(path, no_burn + no_alert)
            with path.open(encoding="utf-8", newline="") as f:
                saved = list(csv.DictReader(f))
            self.assertEqual(len(saved), 12)
            self.assertEqual(saved[0]["recall_pct"], "")
            self.assertEqual(float(saved[6]["recall_pct"]), 0)
        for invalid in [(-1, 1, 1), (0, 1, -1), (1, 1, 2), (1, -1, 0)]:
            with self.assertRaises(ValueError):
                m.counts(*invalid)

    def test_pool_weights_by_observations_and_separates_scales(self):
        rows = []
        for date, predicted, observed in [
            (202101, [0], [0]),
            (202201, [], [10, 11, 12]),
            (202202, [7, 8], []),
            (202203, [2], [1, 2]),
        ]:
            rows.extend(m.score(date, "cells", predicted, observed)[0])
        rows.extend(m.score(202101, "blocks", [0], [0])[0])
        table = {
            (r["year"], r["month"], r["scale"], r["distance_km"]): r
            for r in m.pool(rows)
        }
        self.assertEqual(table["all", 1, "cells", 5]["recall_pct"], 25)
        self.assertEqual(table[2022, "all", "cells", 0]["recall_pct"], 20)
        self.assertEqual(table["all", "all", "cells", 5]["recall_pct"], 50)
        self.assertEqual(table["all", "all", "cells", 5]["predicted"], 4)
        self.assertEqual(table["all", "all", "blocks", 5]["recall_pct"], 100)


class ReferenceTests(unittest.TestCase):
    def test_720_reference_counts_and_tampering(self):
        reference = m.references()
        self.assertEqual(len(reference) * len(m.HIT_FIELDS), 720)
        for (date, _), rec in reference.items():
            hits = [int(rec[k]) for k in m.HIT_FIELDS]
            self.assertEqual(hits, sorted(hits))
            self.assertTrue(0 <= hits[0] <= hits[-1] <= int(rec["observed"]))
            self.assertEqual(bool(rec["match_bits_sha256"]), date % 100 != 12)
        with (
            patch.object(m, "REFERENCE_SHA", "0" * 64),
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            m.references()

    def test_comparison_checks_locations_counts_and_flags(self):
        pred, obs = np.array([5], dtype=">i4"), np.array([5, 6, 7])
        rows, flags = m.score(202101, "cells", pred, obs)
        hashes = m.fingerprints(pred, obs, flags)
        self.assertEqual(hashes["predicted_sha256"], sha256(pack("<q", 5)).hexdigest())
        self.assertEqual(
            hashes["match_bits_sha256"], sha256(bytes([63, 62, 62])).hexdigest()
        )
        rec = {"predicted": "1", "observed": "3", **hashes}
        rec.update({k: str(row["matched"]) for k, row in zip(m.HIT_FIELDS, rows)})
        ref = {(202101, "cells"): rec}
        m.compare(ref, 202101, "cells", rows, hashes)
        with self.assertRaisesRegex(ValueError, "No historical"):
            m.compare(ref, 202601, "cells", rows, hashes)
        for field in rec:
            with self.subTest(field=field), self.assertRaises(ValueError):
                changed = {(202101, "cells"): {**rec, field: "0"}}
                m.compare(changed, 202101, "cells", rows, hashes)
        # December retains counts and location hashes, without per-ID match bytes.
        december = {(202112, "cells"): {**rec, "match_bits_sha256": ""}}
        dec_rows, _ = m.score(202112, "cells", pred, obs)
        m.compare(december, 202112, "cells", dec_rows, hashes)
