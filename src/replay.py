"""Score recorded scan medians with the measured overhead of each prediction."""

import random
from statistics import median
from time import perf_counter_ns

import numpy as np

from .config import FEATURES, NAMES, ORDER_SEED, PREDICTION_ROUNDS, TARGETS
from .dataset import matrix


def measure_predictions(model, features):
    """Measure single-query prediction and scan selection in shuffled rounds."""
    # Measure individual requests, including the choice of the fastest scan.
    inputs = [features[i : i + 1] for i in range(len(features))]

    def choose(i):
        return int(model.predict(inputs[i])[0].argmin())

    order = list(range(len(inputs)))
    predictions = np.array([choose(i) for i in order])
    samples = [[] for i in order]
    rng = random.Random(ORDER_SEED)
    for _ in range(PREDICTION_ROUNDS):
        rng.shuffle(order)
        for i in order:
            start = perf_counter_ns()
            choice = choose(i)
            elapsed = (perf_counter_ns() - start) / 1e6
            if choice != predictions[i]:
                raise RuntimeError("Inconsistent predictions for the same input.")
            samples[i].append(elapsed)
    return predictions, np.array([median(s) for s in samples])


class Replay:
    """One split. Only queries that request a prediction pay its measured cost."""

    def __init__(self, model, rows):
        self.rows = rows
        self.index = np.arange(len(rows))
        self.pg = np.array([NAMES.index(row["native_choice"]) for row in rows])
        self.times = matrix(rows, TARGETS)
        features = matrix(rows, FEATURES)
        costs = np.sort(features[:, 1:4], axis=1)
        if (costs <= 0).any() or (self.times <= 0).any():
            raise ValueError("Scan costs and timings must be positive.")
        self.ratio = costs[:, 1] / costs[:, 0]
        self.best = self.times.min(axis=1)
        self.predicted, self.inference = measure_predictions(model, features)

    def score(self, policy, threshold=None):
        if policy == "selective":
            calls = self.ratio < threshold
        elif policy in ("never", "always"):
            calls = np.full(len(self.rows), policy == "always", dtype=bool)
        else:
            raise ValueError(f"Unknown policy: {policy}")
        chosen = np.where(calls, self.predicted, self.pg)
        runtime = self.times[self.index, chosen]
        overhead = float(self.inference[calls].sum())
        return {
            "policy": policy,
            "threshold": threshold,
            "calls": int(calls.sum()),
            "fastest": int((runtime == self.best).sum()),
            "scan_ms": float(runtime.sum()),
            "inference_ms": overhead,
            "score_ms": float(runtime.sum()) + overhead,
        }

    def display(self, scores):
        print(f"Median prediction: {median(self.inference) * 1000:.2f} microseconds")
        print("Policy       Calls  Fastest  Scan ms   ML ms   Score ms")
        for row in scores:
            print(
                f"{row['policy']:11} {row['calls']:5} {row['fastest']:7} "
                f"{row['scan_ms']:8.3f} {row['inference_ms']:7.3f} {row['score_ms']:9.3f}"
            )
