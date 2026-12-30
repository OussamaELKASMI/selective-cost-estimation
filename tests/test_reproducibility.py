import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import experiment
from src.config import FEATURES, REFERENCE, REPORT_THRESHOLD
from src.dataset import load_dataset, matrix
from src.model_training import train
from src.replay import Replay
from src.threshold_calibration import calibrate
from tests.test_dataset import records


class ReproductionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.out = Path(temp.name)
        cls.parts = load_dataset(REFERENCE / "dataset")
        cls.model = train(cls.parts["train"], cls.out / "training")

    def test_tree(self):
        self.assertEqual((self.model.get_depth(), self.model.get_n_leaves()), (5, 18))
        self.assertEqual(REPORT_THRESHOLD, 1.15)

    def test_training_diagnostics(self):
        """Check every out-of-seed prediction, including ties for fastest."""
        rows = list(records(self.out / "training/training_diagnostics.csv"))
        original = records(REFERENCE / "training/training_diagnostics.csv")
        self.assertEqual(len(rows), 168)
        for row, expected in zip(rows, original, strict=True):
            for key in ("case_id", "seed", "native_choice", "tree_choice"):
                self.assertEqual(row[key], expected[key])
            for scan in ("seq", "idx", "bitmap"):
                key = f"predicted_{scan}_ms"
                self.assertAlmostEqual(float(row[key]), float(expected[key]))
        for policy, count in (("pg", 114), ("tree", 143)):
            fastest = sum(
                float(row[f"{policy}_selected_ms"]) == float(row["best_ms"])
                for row in rows
            )
            self.assertEqual(fastest, count)

    def test_training_rejects_other_partitions(self):
        for split in ("validation", "test"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                train(self.parts["train"] + self.parts[split], self.out / "invalid")

    def recorded_times(self, split, file):
        rows = self.parts[split]
        timings = {
            r["case_id"]: float(r["inference_ms"]) for r in records(REFERENCE / file)
        }
        predictions = self.model.predict(matrix(rows, FEATURES)).argmin(axis=1)
        return patch(
            "src.replay.measure_predictions",
            return_value=(predictions, np.array([timings[r["case_id"]] for r in rows])),
        )

    def test_reference_calibration(self):
        with self.recorded_times(
            "validation", "calibration/validation_diagnostics.csv"
        ):
            threshold = calibrate(
                self.model, self.parts["validation"], self.out / "calibration"
            )
        self.assertEqual(threshold, 1.15)
        for actual, expected in zip(
            records(self.out / "calibration/threshold_sweep.csv"),
            records(REFERENCE / "calibration/threshold_sweep.csv"),
            strict=True,
        ):
            for key in ("threshold", "calls", "fastest"):
                self.assertEqual(actual[key], expected[key])
            self.assertAlmostEqual(
                float(actual["score_ms"]), float(expected["score_ms"])
            )

    def test_historical_savings(self):
        with self.recorded_times("test", "replay/test_cases.csv"):
            replay = Replay(self.model, self.parts["test"])
        native = replay.score("never")
        gate = replay.score("selective", REPORT_THRESHOLD)
        self.assertAlmostEqual(
            100 * (1 - gate["score_ms"] / native["score_ms"]), 2.513380252
        )
        self.assertEqual(replay.score("selective", replay.ratio.min())["calls"], 0)

    def test_default_cli(self):
        with (
            patch.object(experiment, "GENERATED", self.out / "generated"),
            patch.object(experiment, "connect", side_effect=AssertionError),
        ):
            experiment.run([])
        folder = next((self.out / "generated").iterdir())
        report = json.loads((folder / "replay/test_run.json").read_text())
        self.assertEqual([r["fastest"] for r in report["policies"]], [157, 228, 186])
        self.assertEqual([r["calls"] for r in report["policies"]], [0, 252, 53])
        for row, original in zip(
            records(folder / "replay/test_cases.csv"),
            records(REFERENCE / "replay/test_cases.csv"),
            strict=True,
        ):
            for key in (
                "case_id",
                "call",
                "pg",
                "tree",
                "selective",
                "best_ms",
                "selective_ms",
            ):
                self.assertEqual(row[key], original[key])

    def test_reject_test_seeds_in_calibration(self):
        with self.assertRaises(ValueError):
            calibrate(self.model, self.parts["test"], self.out / "invalid")

    def test_fresh_output_isolation(self):
        with (
            patch.object(experiment, "GENERATED", self.out / "fresh"),
            patch.object(experiment, "connect"),
            patch.object(experiment, "get_password"),
            patch("src.data_collection.collect") as collect,
            patch.object(experiment, "load_dataset", return_value=self.parts) as load,
            patch.object(experiment, "train"),
            patch.object(experiment, "evaluate") as evaluate,
        ):
            experiment.run(["--fresh"])
        dataset = collect.call_args.args[1]
        self.assertTrue(dataset.is_relative_to(self.out / "fresh"))
        self.assertEqual(collect.call_args.args[2], 30000)
        load.assert_called_once_with(dataset)
        self.assertEqual(evaluate.call_args.args[-1], 1.15)
