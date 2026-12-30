"""Run the scan-selection study from measured data or a fresh PostgreSQL session."""

import argparse
from datetime import datetime

from src.config import GENERATED, REFERENCE, REPORT_THRESHOLD, ROWS
from src.database import connect, get_password
from src.dataset import load_dataset
from src.evaluation import evaluate
from src.model_training import train
from src.threshold_calibration import calibrate


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--fresh",
        action="store_true",
        help="Collect new PostgreSQL measurements and replay them",
    )
    modes.add_argument(
        "--live", action="store_true", help="Benchmark all four policies on PostgreSQL"
    )
    modes.add_argument(
        "--recalibrate",
        action="store_true",
        help="Repeat validation only, leaving the reference threshold fixed",
    )
    modes.add_argument(
        "--pilot",
        choices=["initial", "warm-cache"],
        help="Repeat a fixed-price pilot study",
    )
    parser.add_argument(
        "--rows",
        type=int,
        choices=[ROWS, 100000, 500000],
        help="Optional collection size for --fresh. Larger scale checks collect only.",
    )
    args = parser.parse_args(argv)
    if args.rows is not None and not args.fresh:
        parser.error("--rows requires --fresh")
    out = GENERATED / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print("Run directory:", out)
    if args.pilot:
        from src.pilot import benchmark
        from src.visualization import plot

        with connect(get_password()) as db:
            prices = benchmark(db, out, args.pilot == "warm-cache")
        plot(prices, out)
        return

    dataset = REFERENCE / "dataset"
    if args.fresh:
        from src.data_collection import collect

        dataset = out / "dataset"
        dataset.mkdir()
        with connect(get_password()) as db:
            collect(db, dataset, args.rows or ROWS)
        if args.rows and args.rows != ROWS:
            return

    parts = load_dataset(dataset)
    model = train(parts["train"], out / "training")
    if args.recalibrate:
        calibrate(model, parts["validation"], out / "calibration")
    elif args.live:
        from src.live_benchmark import benchmark
        from src.visualization import plot_latency

        with connect(get_password()) as db:
            summary = benchmark(
                db, model, parts["test"], out / "live", REPORT_THRESHOLD
            )
        plot_latency(summary, out / "live")
    else:
        evaluate(model, parts["test"], out / "replay", REPORT_THRESHOLD)


if __name__ == "__main__":
    run()
