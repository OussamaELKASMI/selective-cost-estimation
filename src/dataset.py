"""Load a complete experiment and keep its three seed partitions separate."""

import csv
import json
from itertools import product

import numpy as np

from .config import (
    FEATURES,
    LAYOUTS,
    NAMES,
    ORDER_SEED,
    POWERS,
    REPEATS,
    ROWS,
    SCALE,
    SELECTIVITIES,
    SPLITS,
    TARGETS,
    TEMP_BUFFERS,
    WARMUPS,
)


def load_dataset(folder):
    """Validate metadata and unique cases before returning seed partitions."""
    info = json.loads((folder / "run.json").read_text(encoding="utf-8-sig"))
    required = {
        "powers": list(POWERS),
        "layouts": list(LAYOUTS),
        "targets_pct": list(SELECTIVITIES),
        "temp_buffers": TEMP_BUFFERS,
        "order_seed": ORDER_SEED,
        "warmups": WARMUPS,
        "repeats": REPEATS,
        "cases": 504,
        "measured": 45360,
        "cases_with_local_reads": 0,
        "status": "complete",
        "rows": ROWS,
        "price_scale": SCALE,
        "seeds": SPLITS,
        "features": FEATURES,
        "runtime_targets_ms": TARGETS,
    }
    for key, value in required.items():
        if info.get(key) != value:
            raise ValueError(
                f"Unexpected {key} in {folder / 'run.json'}. Expected {value}."
            )

    parts = {name: [] for name in SPLITS}
    remaining = {
        name: set(product(seeds, POWERS, (0, 1), SELECTIVITIES))
        for name, seeds in SPLITS.items()
    }
    ids = set()
    with (folder / "dataset.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            split = row["split"]
            case = (
                int(row["seed"]),
                int(row["power"]),
                int(row["ordered"]),
                float(row["target_pct"]),
            )
            if (
                split not in parts
                or case not in remaining[split]
                or row["case_id"] in ids
            ):
                raise ValueError(f"Invalid or duplicate case {row['case_id']}.")
            if (
                row["warm_ok"] != "1"
                or int(row["local_reads"]) != 0
                or int(row["n"]) != ROWS
                or row["native_choice"] not in NAMES
                or int(row["actual_rows"]) != round(ROWS * case[-1] / 100)
            ):
                raise ValueError(f"Check measurements for case {row['case_id']}.")
            ids.add(row["case_id"])
            remaining[split].remove(case)
            parts[split].append(row)
    if any(remaining.values()):
        raise ValueError("Incomplete dataset. Expected all 504 cases.")
    return parts


def matrix(rows, columns):
    values = np.asarray([[float(row[k]) for k in columns] for row in rows])
    if not np.isfinite(values).all():
        raise ValueError("Found non-finite values.")
    return values


def require_split(rows, split):
    """Reject accidental mixing of training, validation and test seeds."""
    if not rows or any(
        row["split"] != split or int(row["seed"]) not in SPLITS[split] for row in rows
    ):
        raise ValueError(f"Expected only {split} cases.")
