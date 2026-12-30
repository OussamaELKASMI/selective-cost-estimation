"""Collect comparable scan costs and measured runtimes for matched queries."""

import json
import platform
import random
from statistics import median
from time import perf_counter

import psycopg

from .config import (
    FEATURES,
    FLAGS,
    LAYOUTS,
    NODES,
    ORDER_SEED,
    POWERS,
    REPEATS,
    SCALE,
    SELECTIVITIES,
    SPLITS,
    TARGETS,
    WARMUPS,
)
from .data_generation import cutoffs, make_table
from .database import configure_buffers
from .utils import writer


def scan(db, mode, cutoff, expected):
    """Inspect the native plan or time one verified forced scan."""
    # The native plan uses the session defaults. Verify all requested types.
    flags = FLAGS.get(mode, ("DEFAULT",) * 3)
    db.execute(
        f"SET LOCAL enable_seqscan={flags[0]}; "
        f"SET LOCAL enable_indexscan={flags[1]}; "
        f"SET LOCAL enable_bitmapscan={flags[2]}"
    )
    # Keep the parameter type fixed so even very small cutoffs use bigint.
    options = (
        "FORMAT JSON"
        if mode == "native"
        else "ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON"
    )
    report = db.execute(
        f"EXPLAIN ({options}) SELECT * FROM pg_temp.jackets WHERE price < %s::bigint",
        (cutoff,),
    ).fetchone()[0][0]
    node = report["Plan"]
    if mode != "native" and (
        node["Node Type"] != NODES[mode] or node["Actual Rows"] != expected
    ):
        raise RuntimeError(f"Unexpected scan or row count for {mode}: {node}")
    return report


def collect(db, folder, n):
    """Record matched trials and retain incomplete status on interruption."""
    # Use the warm-cache buffer setting before creating any temporary tables.
    configure_buffers(db)
    server = db.execute("SHOW server_version").fetchone()[0]
    buffers = db.execute("SHOW temp_buffers").fetchone()[0]
    config = {
        "server": server,
        "python": platform.python_version(),
        "psycopg": psycopg.__version__,
        "rows": n,
        "temp_buffers": buffers,
        "powers": POWERS,
        "layouts": LAYOUTS,
        "targets_pct": SELECTIVITIES,
        "seeds": SPLITS,
        "warmups": WARMUPS,
        "repeats": REPEATS,
        "order_seed": ORDER_SEED,
        "price_scale": SCALE,
        "features": FEATURES,
        "runtime_targets_ms": TARGETS,
        "status": "incomplete",
    }
    info = folder / "run.json"
    info.write_text(json.dumps(config, indent=2), encoding="utf-8")
    rng = random.Random(ORDER_SEED)
    configs = [
        (split, seed, power, layout)
        for split, seeds in SPLITS.items()
        for seed in seeds
        for power in POWERS
        for layout in LAYOUTS
    ]
    rng.shuffle(configs)
    total, count, dirty, measured = len(configs) * len(SELECTIVITIES), 0, 0, 0
    started = perf_counter()
    print(f"PostgreSQL {server} | {buffers} | {n:,} rows | {total} cases")
    print("Results:", folder.resolve(), flush=True)
    data_writer = raw_writer = None
    with (
        (folder / "dataset.csv").open("w", newline="", encoding="utf-8") as data,
        (folder / "trials.csv").open("w", newline="", encoding="utf-8") as raw,
    ):
        for split, seed, power, layout in configs:
            make_table(db, seed, power, layout, n)
            cases = cutoffs(db, seed, power, n)
            rng.shuffle(cases)
            for target, k, cutoff in cases:
                # Native is a reference plan only. Each alternative is timed separately.
                native = scan(db, "native", cutoff, k)["Plan"]
                key = {
                    "case_id": count + 1,
                    "split": split,
                    "seed": seed,
                    "n": n,
                    "power": power,
                    "ordered": int(layout == "sorted"),
                    "target_pct": target,
                    "price_key": cutoff,
                }
                timings = {mode: [] for mode in FLAGS}
                costs, reads = {}, 0
                modes = list(FLAGS)
                # Each round executes all three scans once in random order.
                for rep in range(1 - WARMUPS, REPEATS + 1):
                    rng.shuffle(modes)
                    for position, mode in enumerate(modes, 1):
                        result = scan(db, mode, cutoff, k)
                        if rep <= 0:
                            continue
                        p = result["Plan"]
                        costs[mode] = p["Total Cost"]
                        timings[mode].append(result["Execution Time"])
                        reads += p["Local Read Blocks"]
                        record = dict(
                            **key,
                            repeat=rep,
                            position=position,
                            scan=mode,
                            actual_node=p["Node Type"],
                            actual_rows=p["Actual Rows"],
                            estimated_rows=p["Plan Rows"],
                            cost=p["Total Cost"],
                            execution_ms=result["Execution Time"],
                            planning_ms=result["Planning Time"],
                            local_hits=p["Local Hit Blocks"],
                            local_reads=p["Local Read Blocks"],
                        )
                        if raw_writer is None:
                            raw_writer = writer(raw, record)
                        raw_writer.writerow(record)
                        measured += 1
                # One training example per query, with three median runtime labels.
                # Never feed actual rows, measured timings, winner or seed into the model.
                med = {m: median(timings[m]) for m in FLAGS}
                best = min(med.values())
                fastest = [m for m in FLAGS if med[m] == best]
                row = dict(
                    **key,
                    actual_rows=k,
                    estimated_fraction=native["Plan Rows"] / n,
                    native_choice=native["Node Type"],
                    native_cost=native["Total Cost"],
                    **{m + "_cost": costs[m] for m in FLAGS},
                    **{m + "_ms": med[m] for m in FLAGS},
                    fastest="|".join(fastest),
                    local_reads=reads,
                    warm_ok=int(reads == 0),
                )
                if data_writer is None:
                    data_writer = writer(data, row)
                data_writer.writerow(row)
                dirty += int(reads > 0)
                count += 1
            db.execute("DROP TABLE pg_temp.jackets")
            raw.flush()
            data.flush()
            print(
                f"{count}/{total} cases | {measured:,} measurements | "
                f"{perf_counter() - started:.0f}s elapsed",
                flush=True,
            )
    if count != total or measured != total * REPEATS * len(FLAGS):
        raise RuntimeError("Missing measurements")
    config.update(
        status="review_cache" if dirty else "complete",
        cases=count,
        measured=measured,
        cases_with_local_reads=dirty,
    )
    info.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Cases with local reads: {dirty}/{count}")
    print(
        "Check flagged cases before training." if dirty else "Warm-cache check passed."
    )
    print("Saved dataset.csv, trials.csv and run.json. Collection complete.")

    if dirty:
        raise ValueError("Unexpected local reads. Review the run before training.")
