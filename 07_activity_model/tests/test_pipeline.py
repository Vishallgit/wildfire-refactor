"""Regional selection, frozen inputs, interrupted fits and forecast-only replay."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

STEP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STEP))
sys.path.insert(0, str(STEP / "tests"))
from synthetic_runs import make_runs
from activity_inputs import Inputs, region_registry, static_order
from evaluation import score_forecast
from predict_activity import predict_activity
from preprocessing_inputs import read_json
from train_activity import train_activity
import training_engine


class Workflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.targets, cls.features, cls.fit = make_runs(cls.root)
        cls.part = Path("12_december/R10")

    def test_registry_and_static_groups(self):
        models = region_registry()
        counts = [sum(m == month for m, _ in models) for month in range(1, 13)]
        self.assertEqual(len(models), 383)
        self.assertEqual(counts, [39, 38, 35, 33, 29, 25, 26, 30, 28, 28, 32, 40])
        self.assertEqual(models[12, "10.0"][0], 10)
        self.assertEqual(models[12, "10.1"][0], 40)
        self.assertNotIn((12, "10"), models)
        names = read_json(self.fit / self.part / "PREPROCESSING_RECEIPT.json")["static_context_names"]
        for month, label in models:
            order = static_order(names, month, label)
            self.assertEqual(sorted(order), list(range(len(names))))
            expected = ("vegetation" if month == 12 and label in ("10.0", "10.1") else "iwashashi")
            self.assertTrue(names[order[56]].startswith("full_region:" + expected + ":"))

    def test_dry_run_and_calendar(self):
        data = Inputs(self.features, self.fit, [12], "10.0", self.targets)
        training = data.region(data.regions[0]).training()
        self.assertEqual(training.x.shape, (17, 24, 396))
        self.assertEqual(training.labels.targets, [y * 100 + 12 for y in range(2004, 2021)])
        self.assertEqual(training.labels.N, 11)
        self.assertEqual(training.calendar[0, [0, -1]].tolist(), [9, 8])
        self.assertTrue(np.isfinite(training.x).all())
        out = self.root / "plan"
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(train_activity(self.targets, self.features, self.fit, [12],
                                             output_dir=out, plan_only=True))
        self.assertFalse(out.exists())
        with self.assertRaises(ValueError):
            Inputs(self.features, self.fit, [12], "10", self.targets)
        with self.assertRaises(ValueError):
            Inputs(self.features, self.fit, list(range(1, 13)), None, self.targets)

    @patch("evaluation.EPOCHS", 50)
    @patch("training_engine.EPOCHS", 50)
    def test_resume_and_replay_without_observations(self):
        out = self.root / "out"
        save = training_engine.save_checkpoint

        def interrupt(path, state):
            save(path, state)
            if state["epoch"] == 25:
                raise KeyboardInterrupt

        args = self.targets, self.features, self.fit, [12]
        with redirect_stdout(io.StringIO()):
            with patch.object(training_engine, "save_checkpoint", interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    train_activity(*args, output_dir=out)
            partial, = out.glob("*.partial")
            self.assertFalse((partial / "manifest.json").exists())
            model = train_activity(*args, resume_dir=partial)
            self.assertFalse(partial.exists())
            with patch("activity_inputs.TargetIndex", side_effect=AssertionError("Target access")):
                result = predict_activity(self.features, self.fit, model, [12], output_dir=out)
        for item in (self.part / "FORECAST.json", Path("activity_forecasts.csv")):
            self.assertEqual((model / item).read_bytes(), (result / item).read_bytes())
        prediction = json.loads((result / self.part / "FORECAST.json").read_text())
        self.assertEqual(prediction["input_cutoff"], 202109)
        self.assertEqual(prediction["target_month"], 202112)
        self.assertEqual(prediction["training_end"], 202012)
        self.assertEqual(prediction["distribution"]["N"], 11)
        with self.assertRaises(ValueError):
            score_forecast(prediction, 3, "wrong")
        self.assertTrue(np.isfinite(score_forecast(prediction, 3, prediction["support_sha256"])
                                    ["distribution"]["nll"]))
        weights = model / self.part / "activity.pt"
        with weights.open("ab") as stream:
            stream.write(b"changed")
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "weights changed"):
            predict_activity(self.features, self.fit, model, [12], output_dir=out)


if __name__ == "__main__":
    unittest.main()
