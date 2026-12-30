"""Shared study design. Scan order must match the runtime labels."""

from pathlib import Path

ROWS = 30_000
REPORT_THRESHOLD = 1.15
SETTINGS = {"max_depth": 5, "min_samples_leaf": 6, "random_state": 916}
# Keep every seed and all its queries in exactly one partition.
SPLITS = {"train": [11, 22], "validation": [33], "test": [44, 55, 66]}
SELECTIVITIES = (0.05, 0.1, 0.5, 1, 2, 5, 10, 15, 20, 30, 40, 50, 60, 80)
POWERS = (1, 2, 4)
LAYOUTS = ("random", "sorted")
WARMUPS, REPEATS, ORDER_SEED = 5, 30, 916
SCALE = 10**15  # Fixed-point key. One price unit equals 10**11 key units.
FLAGS = {
    "seq": ("on", "off", "off"),
    "idx": ("off", "on", "off"),
    "bitmap": ("off", "off", "on"),
}
NODES = {"seq": "Seq Scan", "idx": "Index Scan", "bitmap": "Bitmap Heap Scan"}
FEATURES = ["estimated_fraction", "seq_cost", "idx_cost", "bitmap_cost", "ordered"]
TARGETS = ["seq_ms", "idx_ms", "bitmap_ms"]


NAMES = list(NODES.values())
# Fixed search grid, plus never and always. Lower score wins, then fewer calls.
GRID = [
    1.01,
    1.025,
    1.05,
    1.10,
    1.15,
    1.20,
    1.25,
    1.30,
    1.40,
    1.50,
    1.60,
    1.70,
    1.80,
    1.90,
    2.0,
    2.25,
    2.5,
    3.0,
    4.0,
    6.0,
    10.0,
]


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results" / "reference"
GENERATED = ROOT / "results" / "generated"
TEMP_BUFFERS = "64MB"
PREDICTION_ROUNDS = 51
MAX_PRICE = 10_000
POLICIES = ("native", "cost_only", "always", "selective")
