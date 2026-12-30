from collections import defaultdict
from statistics import median
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from src.config import NAMES, REFERENCE
from src.live_benchmark import RESET, run_one, summarize
from tests.test_dataset import records


class LiveTests(TestCase):
    def test_historical_runs(self):
        folders = list((REFERENCE / "live").iterdir())
        self.assertEqual(len(folders), 6)
        for folder in folders:
            samples = defaultdict(list)
            for row in records(folder / "live_trials.csv"):
                samples[row["case_id"], row["policy"]].append(float(row["wall_ms"]))
            self.assertEqual(len(samples), 1008)
            cases = list(records(folder / "live_cases.csv"))
            self.assertEqual(len(cases), 1008)
            for row in cases:
                for key in (
                    "ml",
                    "postcheck_reads",
                    "wall_ms",
                    "acquire_ms",
                    "decision_ms",
                ):
                    row[key] = float(row[key])
                group = samples[row["case_id"], row["policy"]]
                self.assertEqual(len(group), 30)
                self.assertEqual(median(group), row["wall_ms"])
            for actual, expected in zip(
                summarize(cases), records(folder / "live_summary.csv"), strict=True
            ):
                self.assertEqual(actual["policy"], expected["policy"])
                for key in actual.keys() - {"policy"}:
                    self.assertAlmostEqual(actual[key], float(expected[key]))

    def test_live_choices_and_reset(self):
        for policy, threshold, chosen, calls in [
            ("native", 1.15, 2, 0),
            ("cost_only", 1.15, 0, 0),
            ("always", 1.15, 1, 1),
            ("selective", 1.15, 0, 0),
            ("selective", 1.2, 1, 1),
        ]:
            db, model = Mock(), Mock()
            cursor = db.execute.return_value
            cursor.fetchone.side_effect = [
                ([{"Plan": {"Node Type": name, "Total Cost": cost, "Plan Rows": 1}}],)
                for name, cost in zip(NAMES, [100, 115, 200])
            ]
            cursor.fetchall.return_value = [(1,)]
            model.predict.return_value = np.array([[2, 1, 3]])
            result = run_one(db, model, policy, (10,), 0, 1, 2, threshold)
            self.assertEqual(result["chosen"], NAMES[chosen])
            self.assertEqual(model.predict.call_count, calls)
            if policy == "native":
                self.assertEqual(db.execute.call_count, 1)
            else:
                self.assertEqual(db.execute.call_args.args, (RESET,))
            self.assertAlmostEqual(
                result["wall_ms"],
                sum(
                    result[k + "_ms"]
                    for k in ("acquire", "decision", "setup", "fetch", "reset")
                ),
            )
