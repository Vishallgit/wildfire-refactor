"""Exercise the full three-pass schedule, a mid-pass interruption and forecast replay."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

STEP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STEP), str(STEP / "tests")]
from spatial_fixture import make_runs, forecast_only
from train_spatial import train_spatial, main
from predict_spatial import predict_spatial
import spatial_training as engine


class SpatialTrainingTests(unittest.TestCase):
    def test_schedule(self):
        for p, expected in [(0, 0.00003), (0.05, 0.000165), (0.1, 0.0003),
                            (1.55, 0.000165), (3, 0.00003), (4, 0.00003)]:
            self.assertAlmostEqual(engine.lr_at(p), expected, places=12)

    def test_requires_region_in_one_month(self):
        from contextlib import redirect_stderr
        for flag in (["--region", "10.0"], ["--plan-only", "--resume-dir", "abc"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as problem:
                main(["--features-dir", "f", "--fit-dir", "p", "--targets-dir", "t",
                      "--month", "all", *flag])
            self.assertEqual(problem.exception.code, 2)

    def test_two_complete_runs_and_forecast(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            base = Path(tmp)
            t, f, h = make_runs(base, label="10.1")
            store = forecast_only(f, base / "forecast_only")
            options = dict(targets_dir=t, features_dir=f, fit_dir=h, months=[12], region="10.1",
                           device="cpu", scratch_dir=base, output_dir=base / "out")
            self.assertIsNone(train_spatial(**options, plan_only=True))
            self.assertFalse(options["output_dir"].exists())
            original = train_spatial(**options)
            module = next(original.rglob("FITTED.json")).parent
            receipt = json.loads((module / "TRAINING_INDEX_RECEIPT.json").read_text())
            self.assertEqual(receipt["three_pass_threshold"], 147)
            self.assertEqual(sum(receipt["incomplete_positive_excluded"]), 1)
            self.assertEqual(sorted(p.name for p in module.glob("pass_*.pt")),
                             ["pass_1.0.pt", "pass_2.0.pt", "pass_3.0.pt"])

            update = engine.update
            calls = 0

            def stop(*args):
                nonlocal calls
                calls += 1
                if calls == 21:
                    raise KeyboardInterrupt
                return update(*args)

            with patch.object(engine, "update", side_effect=stop), self.assertRaises(KeyboardInterrupt):
                train_spatial(**options)
            work, = options["output_dir"].glob("*.partial")
            checkpoint = next(work.rglob("resume.pt"))
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(state["progress"]["passes"], 1)
            del state
            with self.assertRaisesRegex(ValueError, "Resume"):
                train_spatial(**options, resume_dir=work.parent / "invalid")
            restored = train_spatial(**options, resume_dir=work)
            other = next(restored.rglob("FITTED.json")).parent
            self.assertEqual((module / "training.jsonl").read_bytes(),
                             (other / "training.jsonl").read_bytes())
            left, right = [json.loads((p / "FITTED.json").read_text()) for p in (module, other)]
            self.assertEqual(left["final_sha256"], right["final_sha256"])
            self.assertEqual(left["passes"], 3)
            self.assertGreaterEqual(left["exposure"], 147)
            self.assertLess(left["exposure"], 150)

            t.rename(base / "no_targets")
            f.rename(base / "no_history")
            predict = dict(features_dir=store, fit_dir=h, model_dir=original, months=[12],
                           region="10.1", device="cpu", output_dir=base / "predictions")
            forecast = predict_spatial(**predict)
            output = next(forecast.rglob("RAW_FORECAST_FROZEN.json"))
            self.assertEqual(output.read_bytes(), (module / output.name).read_bytes())
            report = json.loads(output.read_text())
            self.assertFalse(report["target_outcomes_accessed"])
            self.assertEqual(report["input_cutoff"], 202109)
            self.assertEqual(report["region"], "10.1")
            for name in report["files"]:
                self.assertEqual((module / name).read_bytes(), (output.parent / name).read_bytes())
            logits = np.load(module / "raw_logits.npy", allow_pickle=False)
            self.assertEqual(logits.shape, (3,))
            self.assertTrue(np.isfinite(logits).all())
            with (module / "pass_3.0.pt").open("ab") as altered:
                altered.write(b"changed")
            with self.assertRaisesRegex(ValueError, "incompatible spatial fit"):
                predict_spatial(**predict)


if __name__ == "__main__":
    unittest.main()
