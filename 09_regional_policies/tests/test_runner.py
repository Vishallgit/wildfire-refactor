"""Run the public entry point against paired, synthetic Step 7 and Step 8 outputs."""

import csv
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

STEP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STEP))
from apply_policies import main
from compare_release import _hash, verify
from forecast_inputs import dates, regions
from policy_context import write
from selection import combine, digest, direct, rank, read


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.arange(120, 0, -1, dtype=np.int64)
        self.scores = np.full(120, 0.5, dtype=np.float32)

    def test_order_rounding_and_limits(self):
        for m, mean, want in ((1, 0.49, []), (1, 2.5, [1, 2, 3]), (12, 0.01, [1])):
            k = rank(m, "1", 2025, mean, self.ids, self.scores)
            self.assertEqual(k.original.tolist(), want)
        for label, want in (("10.0", 108), ("26", 108), ("10.1", 120), ("39", 120)):
            k = rank(12, label, 2025, 0.0, self.ids, self.scores)
            self.assertEqual(len(k.candidates), want)
        with self.assertRaises(ValueError):
            regions(12, "10")
        self.assertEqual(regions(12, "10.1")[0].index, 40)
        self.assertEqual(regions(12, "10.0")[0].index, 10)

    def test_special_budgets_and_duplicate_checks(self):
        for label in ("33", "37"):
            a = rank(1, label, 2026, 1.0, self.ids, self.scores)
            b = rank(1, label, 2026, 20.0, self.ids, self.scores)
            self.assertTrue(10 <= len(a.candidates) <= 30)
            np.testing.assert_array_equal(a.candidates, b.candidates)
        r = rank(2, "30", 2025, 0.1, self.ids, self.scores)
        chosen = direct(2, "30", 2025, r)
        self.assertGreater(len(chosen), len(r.candidates))
        np.testing.assert_array_equal(combine(r, r.original, chosen, 2, "30"), chosen)
        with self.assertRaises(ValueError):
            combine(r, r.original, chosen, 2, "18")
        with self.assertRaises(ValueError):
            combine(r, r.original, [1, 1], 2, "30")
        with self.assertRaises(ValueError):
            combine(r, r.original, [500], 2, "30")
        with self.assertRaises(ValueError):
            verify({"30": (_hash(r.original), _hash([1]))}, "30", r.original, chosen)
        verify(
            {"30": (_hash(r.original), _hash(chosen[::-1]))}, "30", r.original, chosen
        )

    def test_invalid_inputs(self):
        for mean, ids, scores in (
            (-1, self.ids, self.scores),
            (1, self.ids, self.scores[:-1]),
            (1, self.ids, self.scores * np.nan),
            (1, self.ids * 0, self.scores),
        ):
            with self.assertRaises(ValueError):
                rank(4, "1", 2025, mean, ids, scores)

    def test_reviewed_august_decision(self):
        issue = dict(
            year=2027,
            month=8,
            region=14,
            approval_reference="test",
            multiplier=1,
            keep_percent=10,
        )
        with self.assertRaisesRegex(ValueError, "annual settings"):
            rank(8, "14", 2027, 0.1, self.ids, self.scores)
        k = rank(8, "14", 2027, 10.4, self.ids, self.scores, {"august_r14": issue})
        self.assertEqual(len(k.candidates), 10)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = TemporaryDirectory()
        self.addCleanup(self.sandbox.cleanup)
        self.root = Path(self.sandbox.name)
        self.a, self.s, self.out = (
            self.root / key for key in ("activity", "spatial", "results")
        )

    def make_forecasts(self, scope, outcomes=False, features_manifest=None):
        ids = np.arange(100, dtype=np.int64)
        scores = -np.arange(100, dtype=np.float32)
        tables = [{}, {}]
        for r in scope:
            dates_in = dates(r.month, 2025)
            common = dict(
                year=2025,
                target_month=202500 + r.month,
                source_months=dates_in,
                input_cutoff=dates_in[-1],
            )
            a = dict(
                **common,
                training_end=202400 + r.month,
                region_index=r.index,
                region_label=r.label,
                distribution=dict(
                    mean=(3.2 if r.month == 6 and r.label == "2" else 1.2), N=100
                ),
            )
            identity = dict(
                month=r.month,
                label=r.label,
                index=r.index,
                map_sha256=r.map_hash,
                forecast_year=2025,
                fragments=len(ids),
                global_block_id_sha256=sha256(ids.tobytes()).hexdigest(),
            )
            files = {}
            folder = self.s / r.folder
            folder.mkdir(parents=True)
            for name, values in (
                ("global_block_id.npy", ids),
                ("raw_logits.npy", scores),
            ):
                np.save(folder / name, values, allow_pickle=False)
                files[name] = digest(folder / name)
            s = dict(
                **common,
                binding=dict(region=identity, fit_receipt_sha256="0" * 64),
                region=r.label,
                files=files,
                all_fragments=100,
                policies_applied=False,
                target_outcomes_accessed=outcomes,
            )
            for table, path, doc in (
                (tables[0], self.a / r.folder / "FORECAST.json", a),
                (tables[1], folder / "RAW_FORECAST_FROZEN.json", s),
            ):
                write(path, doc)
                table[r.folder.as_posix()] = dict(
                    label=r.label, forecast_sha256=digest(path)
                )
        self.features = self.root / "features"
        write(
            self.features / "manifest.json",
            features_manifest or dict(status="COMPLETE", mode="both"),
        )
        shared = digest(self.features / "manifest.json")
        for folder, table, field, other in (
            (self.a, tables[0], "input_hashes", "a" * 64),
            (self.s, tables[1], "inputs", "b" * 64),
        ):
            manifest = dict(status="COMPLETE", forecast_year=2025, regions=table)
            manifest[field] = [shared, other]
            write(folder / "manifest.json", manifest)

    def run_cli(self, *args, success=True):
        cmd = [
            "--year",
            "2025",
            "--activity-dir",
            str(self.a),
            "--spatial-dir",
            str(self.s),
            "--output-dir",
            str(self.out),
            *args,
        ]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            code = main(cmd)
        self.assertEqual(code, 0 if success else 1, err.getvalue())
        if success:
            (final,) = self.out.glob("*/manifest.json")
            self.assertFalse(final.parent.name.endswith(".partial"))
            return final.parent
        self.assertFalse(list(self.out.glob("*/manifest.json")))
        return err.getvalue()

    def test_forecasts_require_the_same_step_5_extraction(self):
        self.make_forecasts(regions(6, "18"))
        cmd = "--month", "6", "--region", "18", "--candidates-only"
        for folder, field in ((self.a, "input_hashes"), (self.s, "inputs")):
            path = folder / "manifest.json"
            original = read(path)
            for hashes in (None, [], [None], ["x" * 64], ["0" * 64]):
                with self.subTest(field=field, hashes=hashes):
                    changed = original.copy()
                    if hashes is None:
                        del changed[field]
                    else:
                        changed[field] = hashes
                    path.write_text(json.dumps(changed), encoding="utf8")
                    self.assertIn("Step 5", self.run_cli(*cmd, success=False))
            path.write_text(json.dumps(original), encoding="utf8")

    def test_supplied_extraction_must_match_and_is_recorded(self):
        self.make_forecasts(regions(6, "18"))
        cmd = "--month", "6", "--region", "18", "--features-dir", str(self.features)
        path = self.features / "manifest.json"
        original = path.read_bytes()
        path.write_text("{}", encoding="utf8")
        self.assertIn("--features-dir", self.run_cli(*cmd, success=False))
        path.write_bytes(original)
        report = read(self.run_cli(*cmd) / "manifest.json")
        self.assertEqual(report["features_manifest_sha256"], digest(path))

    def test_changed_predictor_with_unchanged_manifest(self):
        with (STEP.parent / "input_data/variables.csv").open(encoding="utf-8-sig") as rows:
            fields = [
                dict(name=f["name"], role=f["role"], path=f["relative_path"])
                for f in csv.DictReader(rows)
                if f["role"] != "target"
            ]
        source = self.root / "features"
        (source / "features").mkdir(parents=True)
        hashes = {}
        for field in fields:
            path = source / "features" / (field["name"] + ".nc")
            path.write_bytes(b"original")
            hashes[path.relative_to(source).as_posix()] = digest(path)
        window = dates(6, 2025)
        manifest = dict(
            status="COMPLETE",
            year=2025,
            mode="forecast",
            models=[dict(month=6, windows={"202506": window})],
            dates=window,
            fields=fields,
            feature_sha256=hashes,
        )
        self.make_forecasts(regions(6, "18"), features_manifest=manifest)
        cmd = "--month", "6", "--region", "18", "--features-dir", str(source), "--candidates-only"
        path.write_bytes(b"modified")
        self.assertIn("Step 5 checksum mismatch", self.run_cli(*cmd, success=False))
        path.write_bytes(b"original")
        self.run_cli(*cmd)

    def test_year_of_candidates(self):
        self.make_forecasts(r for month in range(1, 13) for r in regions(month))
        folder = self.run_cli("--month", "all", "--candidates-only")
        report = read(folder / "manifest.json")
        self.assertEqual(report["stage"], "candidates")
        self.assertEqual(len(report["regions"]), 383)
        self.assertEqual(report["regions"]["12_december/R40"]["label"], "10.1")
        self.assertFalse(list(folder.rglob("policy.csv")))

    def test_full_direct_rule_and_block_centres(self):
        self.make_forecasts(regions(6, "18"))
        folder = self.run_cli("--month", "June", "--region", "18") / "06_june/R18"
        self.assertEqual(
            read(folder / "selection_summary.json")["counts"]["overlap"], 1
        )
        with (folder / "combined.csv").open(encoding="utf8") as stream:
            first = next(csv.DictReader(stream))
        self.assertEqual(
            (first["latitude"], first["longitude"]), ("-43.9925", "110.0075")
        )
        self.assertEqual(
            (first["original_model"], first["regional_policy"]), ("1", "1")
        )

    def test_no_observations_or_changed_forecasts(self):
        (r,) = regions(4, "2")
        self.make_forecasts([r], outcomes=True)
        cmd = "--month", "4", "--region", "2"
        self.assertIn("scope", self.run_cli(*cmd, success=False))
        (self.a / r.folder / "FORECAST.json").write_text("{}", encoding="utf8")
        self.assertIn("Unexpected file", self.run_cli(*cmd, success=False))

    def test_feature_rule_requires_predictors(self):
        self.make_forecasts(regions(6, "2"))
        self.assertIn(
            "--features-dir",
            self.run_cli("--month", "6", "--region", "2", success=False),
        )


if __name__ == "__main__":
    unittest.main()
