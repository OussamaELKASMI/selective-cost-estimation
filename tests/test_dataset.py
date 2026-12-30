import csv
import hashlib
from collections import defaultdict
from statistics import median
from unittest import TestCase

from src.config import NODES, REFERENCE, ROOT
from src.dataset import load_dataset


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


class DatasetTests(TestCase):
    def test_historical_files(self):
        files = list(records(ROOT / "results/manifest.csv"))
        self.assertEqual(len({r["new_path"] for r in files}), 46)
        for row in files:
            data = (ROOT / row["new_path"]).read_bytes()
            self.assertEqual(
                hashlib.sha256(data).hexdigest(), row["sha256"], row["new_path"]
            )

    def test_partitions(self):
        parts = load_dataset(REFERENCE / "dataset")
        for key, seeds in [
            ("train", {11, 22}),
            ("validation", {33}),
            ("test", {44, 55, 66}),
        ]:
            self.assertEqual({int(r["seed"]) for r in parts[key]}, seeds)
            self.assertEqual(len(parts[key]), 84 * len(seeds))

    def test_scan_trials(self):
        folder = REFERENCE / "dataset"
        samples = defaultdict(dict)
        for trial in records(folder / "trials.csv"):
            self.assertEqual(trial["actual_node"], NODES[trial["scan"]])
            group = samples[trial["case_id"], trial["scan"]]
            rep = int(trial["repeat"])
            self.assertNotIn(rep, group)
            group[rep] = float(trial["execution_ms"])
        self.assertEqual(len(samples), 1512)
        for row in records(folder / "dataset.csv"):
            for scan in NODES:
                group = samples[row["case_id"], scan]
                self.assertEqual(set(group), set(range(1, 31)))
                self.assertEqual(median(group.values()), float(row[scan + "_ms"]))
