"""Fixed-price pilot studies with the original integer price scale."""

import random
from statistics import median

from psycopg import sql

from .config import FLAGS, MAX_PRICE, NODES, ORDER_SEED, REPEATS, ROWS, WARMUPS
from .database import configure_buffers
from .utils import write_csv

SCAN_FLAGS = {NODES[key]: value for key, value in FLAGS.items()}
SEED = 0.11
PRICE_FILTER = 1_000
DISTRIBUTIONS = {
    "Uniform": (1, "jackets_uniform"),
    "Moderate Skew": (2, "jackets_moderate"),
    "High Skew": (4, "jackets_high"),
}


def create_table(conn, table, power):
    """Generate the same jacket prices directly in each table."""
    name = sql.Identifier(table)
    conn.execute(
        sql.SQL("""
        CREATE TEMP TABLE {} (
            id INTEGER PRIMARY KEY,
            price INTEGER NOT NULL,
            description TEXT NOT NULL
        )
    """).format(name)
    )
    # Reuse the same random draws. Only the exponent changes.
    conn.execute("SELECT setseed(%s)", (SEED,))
    conn.execute(
        sql.SQL("""
        INSERT INTO {}
        SELECT i, floor(power(random(), %s) * %s)::integer, repeat('X', 64)
        FROM generate_series(1, %s) AS g(i)
    """).format(name),
        (power, MAX_PRICE, ROWS),
    )

    # Read the histogram data from the actual table being tested.
    prices = [r[0] for r in conn.execute(sql.SQL("SELECT price FROM {}").format(name))]
    if len(prices) != ROWS or not 0 <= min(prices) <= max(prices) < MAX_PRICE:
        raise RuntimeError(f"Invalid data in {table}")

    # Build the same B-tree and collect planner statistics once.
    conn.execute(sql.SQL("CREATE INDEX ON {} (price)").format(name))
    conn.execute(sql.SQL("ANALYZE {}").format(name))
    return prices


def measure(conn, table, requested, expected_rows):
    """Run the same query for all methods. Check the actual scan and row count."""
    # SET LOCAL lasts for this transaction only. Native uses the original settings.
    for setting, value in zip(
        ("enable_seqscan", "enable_indexscan", "enable_bitmapscan"),
        SCAN_FLAGS.get(requested, ("DEFAULT",) * 3),
    ):
        # Both tokens come from fixed internal lists, never user input.
        conn.execute(f"SET LOCAL {setting} = {value}")

    # TIMING OFF disables per-node timing. Total server execution time is still recorded.
    query = sql.SQL("""
        EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON)
        SELECT * FROM {} WHERE price < %s
    """).format(sql.Identifier(table))
    report = conn.execute(query, (PRICE_FILTER,)).fetchone()[0][0]
    plan = report["Plan"]
    actual = plan["Node Type"]
    if requested != "Native" and actual != requested:
        raise RuntimeError(f"{table}: requested {requested}, got {actual}")
    if plan["Actual Rows"] != expected_rows:
        raise RuntimeError(f"{table}: unexpected number of rows")
    est = plan["Plan Rows"]
    return {
        "requested": requested,
        "actual": actual,
        "rows": expected_rows,
        "estimated_rows": est,
        "cost_units": plan["Total Cost"],
        "q_error": max(est, expected_rows) / min(est, expected_rows)
        if min(est, expected_rows) > 0
        else None,
        "planning_ms": report["Planning Time"],
        "execution_ms": report["Execution Time"],
        "local_hits": plan["Local Hit Blocks"],
        "local_reads": plan["Local Read Blocks"],
    }


def benchmark(conn, output, warm_cache):
    """Run the initial or warm-cache pilot on its own connection."""
    warmups, repeats = (WARMUPS, REPEATS) if warm_cache else (2, 15)

    # Verify the data and record PostgreSQL's unrestricted choice first.
    # This setting affects only this connection. Set it before any temporary table.
    if warm_cache:
        configure_buffers(conn)
    buffers = conn.execute("SHOW temp_buffers").fetchone()[0]
    print(
        f"Temporary buffers: {buffers} | Warm-ups: {warmups} | Measured rounds: {repeats}"
    )
    version = conn.execute("SHOW server_version").fetchone()[0]
    print(f"Connected to {conn.info.dbname} on PostgreSQL {version}")
    prices, counts, native = {}, {}, {}
    for label, (power, table) in DISTRIBUTIONS.items():
        values = create_table(conn, table, power)
        prices[label] = values
        count = sum(p < PRICE_FILTER for p in values)
        counts[label] = count
        first = measure(conn, table, "Native", count)
        native[label] = first["actual"]
        print(
            f"\n{label}: {len(values):,} jackets, min {min(values)}, max {max(values)}"
        )
        print(
            f"Mean price {sum(values) / len(values):.2f}, eligible {count:,} ({count / len(values):.2%})"
        )
        print(
            f"Native plan: {first['actual']}, estimated rows: {first['estimated_rows']}, "
            f"cost: {first['cost_units']}, Q-error: {first['q_error']:.4f}"
        )

    # Warm up every combination, then shuffle the order in each measured round.
    # Native is a reference policy. Its scan also appears among the three candidates.
    rng = random.Random(ORDER_SEED)
    jobs = [
        (label, mode) for label in DISTRIBUTIONS for mode in ("Native", *SCAN_FLAGS)
    ]
    trials = []
    for rep in range(1 - warmups, repeats + 1):
        rng.shuffle(jobs)
        for position, (label, mode) in enumerate(jobs, 1):
            power, table = DISTRIBUTIONS[label]
            row = measure(conn, table, mode, counts[label])
            if mode == "Native" and row["actual"] != native[label]:
                raise RuntimeError(
                    f"Native plan changed for {label}. Inspect before comparing."
                )
            if rep > 0:  # Discard warm-ups and the initial observation.
                trials.append(
                    dict(
                        server=version,
                        distribution=label,
                        power=power,
                        cutoff=PRICE_FILTER,
                        repeat=rep,
                        position=position,
                        **row,
                    )
                )
    # Preserve all measured runs, including any with local reads.
    write_csv(output / "trials.csv", trials)
    affected = sum(t["local_reads"] > 0 for t in trials)
    print(f"Measured runs with local reads: {affected}/{len(trials)}")
    if affected:
        print("WARNING: Cache conditions varied. Treat the ranking as provisional.")
    else:
        print("Warm-cache check passed. Timing variation may still occur.")

    # Rank the three scan methods by median execution time, excluding planning.
    # Compare the native choice using the same forced samples as the alternatives.
    summary = []
    print(f"\nMedian server execution time in ms ({repeats} runs per case)")
    for label in DISTRIBUTIONS:
        times = {
            mode: median(
                t["execution_ms"]
                for t in trials
                if t["distribution"] == label and t["requested"] == mode
            )
            for mode in ("Native", *SCAN_FLAGS)
        }
        best = min(times[m] for m in SCAN_FLAGS)
        winners = [m for m in SCAN_FLAGS if times[m] == best]
        choice = native[label]
        gap = times[choice] - best if choice in SCAN_FLAGS else None
        print(f"\n{label}")
        for mode in SCAN_FLAGS:
            print(f"  {mode:18} {times[mode]:.3f} ms")
        print(f"  PostgreSQL chose: {choice} (native median {times['Native']:.3f} ms)")
        print(f"  Lowest median: {', '.join(winners)}")
        if gap is not None:
            print(f"  Gap to lowest median: {gap:.3f} ms")
        # Show how often each method won. Equal times count as ties.
        group = [t for t in trials if t["distribution"] == label]
        wins = {method: 0 for method in SCAN_FLAGS}
        ties = 0
        for rep in range(1, repeats + 1):
            runs = [
                t for t in group if t["repeat"] == rep and t["requested"] != "Native"
            ]
            shortest = min(t["execution_ms"] for t in runs)
            first = [t["requested"] for t in runs if t["execution_ms"] == shortest]
            if len(first) == 1:
                wins[first[0]] += 1
            else:
                ties += 1
        misses = sum(t["local_reads"] > 0 for t in group)
        print(f"  Round wins: {wins}, ties: {ties}")
        print(f"  Runs with local reads: {misses}/{len(group)}")
        summary.append(
            {
                "temp_buffers": buffers,
                "warmups": warmups,
                "repeats": repeats,
                "runs_with_reads": misses,
                "ties": ties,
                **{k + "_wins": v for k, v in wins.items()},
                "distribution": label,
                "rows": counts[label],
                "native_choice": choice,
                "lowest_median": " / ".join(winners),
                "gap_ms": gap,
                **{k + "_ms": v for k, v in times.items()},
            }
        )
    write_csv(output / "summary.csv", summary)
    return prices
