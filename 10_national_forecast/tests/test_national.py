"""Coverage of the two national stages, including the public CLI and Step 9 handoff."""

import csv
from contextlib import redirect_stdout, redirect_stderr
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from generate_forecast import main, verify_release, recipe_path
from merge import merge, id_hash
from national import select, _groups
from regional_inputs import october_mode, saved_panel
from apply_policies import export
from forecast_inputs import dates, regions, ForecastRuns
from policy_context import write
from selection import digest, direct, rank, read


class NationalTests(unittest.TestCase):
    def test_shared_and_empty_regions(self):
        u = merge({"10.0": ([5, 3], [5]), "10.1": ([], [3, 1]), "1": ([], [])})
        self.assertEqual(
            u.counts(),
            dict(original=2, policy=3, overlap=2, unique=3, regional_entries=4),
        )
        self.assertEqual(u.sources[3], (["10.0"], ["10.1"]))
        self.assertEqual(id_hash(u.ids), id_hash([5, 1, 3]))
        self.assertEqual(merge({"1": ([], [])}).counts()["unique"], 0)
        for invalid in ([1, 1], [-1], [3.5], [3825000]):
            with self.assertRaises(ValueError):
                merge({"1": ([], invalid)})

    def test_all_limits_empty_and_full(self):
        for month in range(1, 12):
            rules = read(recipe_path(month, None))
            for n in (0, 417):
                ids = np.arange(n, dtype=np.int64)
                x = np.full((n, 8), 0.5)
                policy = ids % 5 != 0
                x[:, 7] = ids % 5 == 1
                selected, trace = select(month, ids, policy, x, rules)
                self.assertTrue(np.all(selected[1:] > selected[:-1]))
                self.assertEqual(
                    len(selected), sum(r["kept"] for r in trace["groups"].values())
                )
                self.assertEqual(
                    n, sum(r["available"] for r in trace["groups"].values())
                )
                for group in trace["groups"].values():
                    ceiling = group["basis_points"] * group["reference"] // 10000
                    self.assertEqual(group["kept"], min(group["available"], ceiling))

    def test_ties_and_quota_reference(self):
        ids = np.arange(100)
        x = np.zeros((100, 8))
        p = ids >= 50
        got, trace = select(10, ids, p, x, read(recipe_path(10, "v2")))
        # 23.05% of 50 originals and 71.05% of all 100 (only 50 eligible).
        np.testing.assert_array_equal(got, np.r_[0:11, 50:100])
        self.assertEqual(trace["groups"]["policy"]["budget"], 71)
        x[0, 7] = 1
        with self.assertRaises(ValueError):
            select(10, ids, p, x, read(recipe_path(10, "v2")))

    def test_anchor_and_boundaries(self):
        ids = np.array([0, 1, 4, 5, 2250, 11250])
        x = np.zeros((len(ids), 8))
        x[2, 1] = 1
        p = np.ones(len(ids), dtype=bool)
        groups = dict(_groups(ids, p, x, "tile5"))
        self.assertEqual(ids[groups["policy_a"]].tolist(), [4, 5, 11250])
        x[:, 3] = [0.0, 0.49, 0.5, 0.51, 1.0, 0.1]
        self.assertEqual(
            ids[dict(_groups(ids, p, x, "rain"))["policy_a"]].tolist(), [4, 5, 2250]
        )

    def test_row_reduction_for_september_to_november(self):
        from national import _rank

        rng = np.random.default_rng(3915)
        panel = np.round(rng.random((4000, 8)), 1)
        ids = np.arange(len(panel))
        for m in (9, 10, 11):
            rule = read(recipe_path(m, None))
            key = "policy" if m == 10 else "policy_a"
            weights = rule[key]["weights"]
            order = _rank(ids, panel, ids >= 0, weights, row_sum=True)
            expected = np.lexsort((ids, -np.sum(panel * weights, axis=1)))
            np.testing.assert_array_equal(order, expected)

    def test_october_versions(self):
        newer = {"october_version": "v2"}
        self.assertEqual(october_mode(newer, 2023, "auto"), "v6")
        self.assertEqual(october_mode(newer, 2026, "auto"), "v2")
        self.assertEqual(october_mode({}, 2022, "v1"), "v1")
        for d, y, v in [({}, 2021, "auto"), (newer, 2026, "v6"), (newer, 2024, "v1")]:
            with self.assertRaises(ValueError):
                october_mode(d, y, v)

    def test_february_2027_only(self):
        ids = np.arange(700, dtype=np.int64)
        ranking = rank(2, "30", 2027, 16.764565735770514, ids, -ids.astype(float))
        np.testing.assert_array_equal(direct(2, "30", 2027, ranking), ids[:90])
        with self.assertRaises(ValueError):
            direct(2, "30", 2028, ranking)

    def test_never_claim_count_only_match(self):
        u = merge({"1": ([0], [])})
        with self.assertRaisesRegex(ValueError, "10A union differs"):
            verify_release(2, 2025, None, u)
        with self.assertRaisesRegex(ValueError, "No saved national"):
            verify_release(3, 2027, None, u)

    def test_reject_different_panel(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.npz"
            np.savez(
                path,
                ids=np.arange(2),
                policy=np.zeros(2, dtype=bool),
                X=np.zeros((2, 8)),
            )
            with self.assertRaisesRegex(ValueError, "panel"):
                saved_panel(path, merge({"1": ([0], [1])}))


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.a, self.s, self.p, self.out = (
            self.base / n for n in ("a", "s", "p", "out")
        )

    def cli(self, *args, ok=True):
        cmd = [
            "--year",
            "2025",
            "--policies-dir",
            str(self.p),
            "--output-dir",
            str(self.out),
            *args,
        ]
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            status = main(cmd)
        self.assertEqual(status, 0 if ok else 1, err.getvalue())
        if ok:
            path = sorted(
                p for p in self.out.iterdir() if not p.name.endswith(".partial")
            )[-1]
            self.assertEqual(read(path / "manifest.json")["status"], "COMPLETE")
            return path
        return err.getvalue()

    def test_real_forecast_readers_and_checksum(self):
        scope = regions(2)
        tables = [{}, {}]
        for r in scope:
            # Consecutive regions share a block. No observed fires are used.
            ids = np.arange(120, dtype=np.int64) + (r.index - 1) * 119
            window = dates(2, 2025)
            common = dict(
                year=2025,
                target_month=202502,
                source_months=window,
                input_cutoff=202411,
            )
            a = dict(
                **common,
                training_end=202402,
                region_index=r.index,
                region_label=r.label,
                distribution=dict(mean=1.1, N=120),
            )
            folder = self.s / r.folder
            folder.mkdir(parents=True)
            files = {}
            for name, values in [
                ("global_block_id.npy", ids),
                ("raw_logits.npy", -ids.astype(np.float32)),
            ]:
                np.save(folder / name, values)
                files[name] = digest(folder / name)
            identity = dict(
                month=2,
                label=r.label,
                index=r.index,
                map_sha256=r.map_hash,
                forecast_year=2025,
                fragments=120,
                global_block_id_sha256=sha256(ids.tobytes()).hexdigest(),
            )
            s = dict(
                **common,
                binding=dict(region=identity, fit_receipt_sha256="0" * 64),
                region=r.label,
                files=files,
                all_fragments=120,
                policies_applied=False,
                target_outcomes_accessed=False,
            )
            for table, path, doc in [
                (tables[0], self.a / r.folder / "FORECAST.json", a),
                (tables[1], folder / "RAW_FORECAST_FROZEN.json", s),
            ]:
                write(path, doc)
                table[r.folder.as_posix()] = dict(
                    label=r.label, forecast_sha256=digest(path)
                )
        features = self.base / "features"
        features.mkdir()
        write(features / "manifest.json", {"forecast_year": 2025})
        source = digest(features / "manifest.json")
        for root, table, field in [
            (self.a, tables[0], "input_hashes"),
            (self.s, tables[1], "inputs"),
        ]:
            write(
                root / "manifest.json",
                {"status": "COMPLETE", "forecast_year": 2025, "regions": table, field: [source]},
            )
        runs = ForecastRuns(self.a, self.s, 2025)
        records = {}
        for r in scope:
            value = runs.load(r, {})
            a = value.ranking
            records[r.folder.as_posix()] = export(
                self.p / r.folder,
                r,
                2025,
                value,
                (a.original, a.candidates[:10]),
                "fixture",
                None,
                {},
            )
        write(
            self.p / "manifest.json",
            dict(
                status="COMPLETE",
                year=2025,
                format="wildfire-regional-v1",
                stage="policies",
                regions=records,
                features_manifest_sha256=source,
            ),
        )
        args = (
            "--month",
            "February",
            "--activity-dir",
            str(self.a),
            "--spatial-dir",
            str(self.s),
        )
        folder = self.cli(*args, "--save-panels") / "02_february"
        info = read(folder / "summary.json")
        self.assertEqual(info["regions"], 38)
        self.assertTrue(0 < info["filtered"]["count"] <= info["union"]["count"])
        self.assertEqual(
            info["filtered"]["ids_sha256"], id_hash(np.load(folder / "filtered.npy"))
        )
        self.assertEqual(read(folder.parent / "manifest.json")["features_manifest_sha256"], source)
        self.assertIn("union differs", self.cli(*args, "--compare", ok=False))
        self.cli(*args, "--features-dir", str(features))
        (features / "manifest.json").write_text("{}", encoding="utf-8")
        self.assertIn("Step 5", self.cli(*args, "--features-dir", str(features), ok=False))

        manifest = self.p / "manifest.json"
        original = manifest.read_bytes()
        stale = read(manifest)
        stale["features_manifest_sha256"] = "f" * 64
        manifest.write_text(json.dumps(stale), encoding="utf-8")
        self.assertIn("Step 9 used a different Step 5", self.cli(*args, ok=False))
        manifest.write_bytes(original)
        with (self.p / scope[0].folder / "selections.npz").open("ab") as f:
            f.write(b"x")
        self.assertIn("Unexpected file contents", self.cli(*args, ok=False))

    def test_all_383_regions_and_partial_rejection(self):
        entries = {}
        for m in range(1, 13):
            for r in regions(m):
                folder = self.p / r.folder
                folder.mkdir(parents=True)
                f = folder / "selections.npz"
                np.savez(
                    f,
                    original=[0],
                    policy=[r.index],
                    candidates=[0, r.index],
                    combined=[0, r.index],
                )
                counts = dict(original=1, policy=1, candidates=2, combined=2, overlap=0)
                path = folder / "selection_summary.json"
                write(
                    path,
                    dict(
                        year=2025,
                        month=m,
                        region=r.label,
                        region_index=r.index,
                        map_sha256=r.map_hash,
                        counts=counts,
                        files={f.name: digest(f)},
                    ),
                )
                entries[r.folder.as_posix()] = dict(
                    label=r.label, counts=counts, summary_sha256=digest(path)
                )
        doc = dict(
            status="COMPLETE",
            year=2025,
            stage="policies",
            format="wildfire-regional-v1",
            october_version="v2",
            regions=entries,
        )
        record = self.p / "manifest.json"
        write(record, doc)
        path = self.cli("--month", "all", "--union-only")
        self.assertEqual(read(path / "manifest.json")["regions"], 383)
        with (path / "12_december/union.csv").open(encoding="utf8") as f:
            row = next(csv.DictReader(f))
            self.assertEqual(row["latitude"], "-43.9925")
            labels = json.loads(row["original_model_regions"])
            self.assertIn("10.0", labels)
            self.assertIn("10.1", labels)
        self.assertFalse((path / "12_december/filtered.npy").exists())
        del entries["12_december/R40"]
        record.write_text(json.dumps(doc), encoding="utf8")
        self.assertIn(
            "Incomplete", self.cli("--month", "December", "--union-only", ok=False)
        )
