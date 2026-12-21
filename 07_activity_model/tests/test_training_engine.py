"""Synthetic CPU training, checkpoint identity and exact dropout replay."""

from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from activity_inputs import CountData, TrainingBatch
import training_engine as engine


class TrainingEngineTests(unittest.TestCase):
    def test_learning_rate_warmup_and_cosine_decay(self):
        self.assertEqual(engine.EPOCHS, 600)
        self.assertEqual(engine.CHECKPOINT_INTERVAL, 25)
        rates = np.array([engine.learning_rate(i) for i in range(1, 601)])
        self.assertAlmostEqual(rates[0], 0.000115)
        self.assertAlmostEqual(rates[59], 0.001)
        self.assertAlmostEqual(rates[329], 0.00055)
        self.assertAlmostEqual(rates[-1], 0.0001)
        self.assertTrue(np.all(np.diff(rates[:60]) > 0))
        self.assertTrue(np.all(np.diff(rates[59:]) < 0))
        for epoch in (0, 601):
            with self.assertRaises(ValueError):
                engine.learning_rate(epoch)

    @patch.object(engine, "EPOCHS", 50)
    def test_cpu_full_batch_and_exact_restart(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(random.setstate, random.getstate())
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        control = Path(temp.name) / "control"
        resumed = Path(temp.name) / "resumed"
        control.mkdir()
        resumed.mkdir()

        rng = np.random.default_rng(42)
        labels = CountData(N=100, targets=[200406, 200606, 200706], counts=[0, 4, 11],
                           excluded=[200506], support_sha256="a" * 64, rows=[])
        batch = TrainingBatch(labels, rng.normal(size=(3, 24, 396)).astype(np.float32),
                              np.tile((np.arange(24, dtype=np.int64) + 3) % 12, (3, 1)),
                              rng.normal(size=64).astype(np.float32))
        identity = dict(region="3", data=batch.identity())
        forward = engine.ActivityModel.forward
        visits = []

        def checked_forward(model, x, cm, target, static):
            self.assertEqual(torch.get_num_threads(), 2)
            self.assertEqual(x.device.type, "cpu")
            self.assertTrue(model.training)
            self.assertTrue(np.array_equal(x.numpy(), batch.x))
            self.assertTrue(np.array_equal(cm.numpy(), batch.calendar))
            self.assertTrue(np.array_equal(static.numpy(), batch.static))
            self.assertEqual(target.tolist(), [5, 5, 5])
            visits.append(x.shape[0])
            return forward(model, x, cm, target, static)

        with patch.object(engine.ActivityModel, "forward", checked_forward):
            uninterrupted = engine.train(control, batch, identity)
        self.assertEqual(visits, [3] * 50)

        save = engine.save_checkpoint

        def interrupt(path, state):
            save(path, state)
            if path.name == "resume.pt" and state["epoch"] == 25:
                raise InterruptedError("after epoch 25")

        with patch.object(engine, "save_checkpoint", interrupt):
            with self.assertRaisesRegex(InterruptedError, "after epoch 25"):
                engine.train(resumed, batch, identity)
        checkpoint = resumed / "resume.pt"
        self.assertEqual(engine.load_checkpoint(checkpoint, identity)["epoch"], 25)
        self.assertFalse((resumed / "activity.pt").exists())
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            engine.train(resumed, batch, dict(identity, region="4"))

        with patch.object(engine.ActivityModel, "forward", checked_forward):
            restarted = engine.train(resumed, batch, identity)
        self.assertEqual(visits, [3] * 75)
        self.assertEqual(restarted, uninterrupted)
        self.assertEqual((control / "training_curve.csv").read_bytes(),
                         (resumed / "training_curve.csv").read_bytes())
        expected = engine.load_checkpoint(control / "activity.pt", identity)
        actual = engine.load_checkpoint(resumed / "activity.pt", identity)
        for key in ("model", "reference"):
            self.assertEqual(expected[key].keys(), actual[key].keys())
            for name, tensor in expected[key].items():
                self.assertTrue(torch.equal(tensor, actual[key][name]), f"{key}.{name}")


if __name__ == "__main__":
    unittest.main()
