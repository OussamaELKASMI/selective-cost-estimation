"""Measure the full client-side latency of four scan-selection policies."""

import json
import random
from statistics import mean, median
from time import perf_counter_ns as clock

import numpy as np
import sklearn

from .config import NAMES, ORDER_SEED, POLICIES, REPEATS, ROWS, SETTINGS, WARMUPS
from .data_generation import make_table
from .database import configure_buffers
from .dataset import require_split
from .utils import write_csv
from .utils import writer as csv_writer

QUERY = "SELECT * FROM pg_temp.jackets WHERE price < %s::bigint"
EXPLAIN = "EXPLAIN (FORMAT JSON) " + QUERY
CHECK = "EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) " + QUERY
FLAGS = ("enable_seqscan", "enable_indexscan", "enable_bitmapscan")
MODES = [
    "; ".join(
        f"SET LOCAL {k} = {'on' if j == i else 'off'}" for j, k in enumerate(FLAGS)
    )
    for i in range(3)
]
RESET = "; ".join(f"SET LOCAL {k} = DEFAULT" for k in FLAGS)


def group_cases(test_rows):
    groups = {}
    for row in test_rows:
        key = tuple(int(row[k]) for k in ("seed", "power", "ordered"))
        groups.setdefault(key, []).append(row)
    return groups


def inspect_plans(db, args, expected):
    # Untimed verification. The timed queries below use real SELECT and fetchall.
    plans = []
    for mode in range(4):
        if mode < 3:
            db.execute(MODES[mode])
        else:
            db.execute(RESET)
        p = db.execute(CHECK, args).fetchone()[0][0]["Plan"]
        if p["Actual Rows"] != expected or (mode < 3 and p["Node Type"] != NAMES[mode]):
            raise RuntimeError("Unexpected scan or qualifying row count")
        plans.append(p)
    return plans


def run_one(db, model, policy, args, ordered, expected, native, threshold):
    """Time one policy from candidate acquisition through session reset."""
    # Charge each non-native policy for live cost acquisition on every call.
    # Native executes directly without any extra planner requests.
    calls = 0
    ratio = None
    start = clock()
    if policy == "native":
        chosen = native
        acquired = decided = ready = start
    else:
        costs = []
        for mode in range(3):
            db.execute(MODES[mode])
            plan = db.execute(EXPLAIN, args).fetchone()[0][0]["Plan"]
            if plan["Node Type"] != NAMES[mode]:
                raise RuntimeError("Unexpected candidate scan")
            costs.append(plan["Total Cost"])
            if mode == 0:
                fraction = plan["Plan Rows"] / ROWS
        acquired = clock()
        # Cost-only isolates the cost of asking for alternatives without ML.
        if policy == "selective":
            first, second, _ = sorted(costs)
            ratio = second / first
        if policy == "always" or (policy == "selective" and ratio < threshold):
            calls = 1
            chosen = int(
                model.predict(np.array([[fraction, *costs, ordered]]))[0].argmin()
            )
        else:
            chosen = costs.index(min(costs))
        decided = clock()
        db.execute(MODES[chosen])
        ready = clock()
    # Includes server planning, execution, result transfer and Python decoding.
    rows = db.execute(QUERY, args).fetchall()
    fetched = clock()
    if policy != "native":
        db.execute(RESET)  # Charge restoring the default settings to this policy.
    stop = clock()
    if len(rows) != expected:
        raise RuntimeError("Query returned an unexpected number of rows")
    return {
        "policy": policy,
        "chosen": NAMES[chosen],
        "ml": calls,
        "ratio": ratio,
        "acquire_ms": (acquired - start) / 1e6,
        "decision_ms": (decided - acquired) / 1e6,
        "setup_ms": (ready - decided) / 1e6,
        "fetch_ms": (fetched - ready) / 1e6,
        "reset_ms": (stop - fetched) / 1e6,
        "wall_ms": (stop - start) / 1e6,
    }


def benchmark(db, model, test_rows, out, threshold):
    """Run paired, randomized rounds including client-side overhead."""
    require_split(test_rows, "test")
    groups = group_cases(test_rows)
    out.mkdir()
    # Pair policies within rounds. All access the same data and predicate.
    configure_buffers(db)
    server = db.execute("SHOW server_version").fetchone()[0]
    print(f"PostgreSQL {server} | {WARMUPS} warm-ups | {REPEATS} timed rounds")
    rng = random.Random(ORDER_SEED)
    keys = list(groups)
    rng.shuffle(keys)
    cases = []
    writer = None
    began = clock()
    with (out / "live_trials.csv").open("w", encoding="utf-8", newline="") as raw:
        for key in keys:
            seed, power, ordered = key
            make_table(db, seed, power, "sorted" if ordered else "random", ROWS)
            rng.shuffle(groups[key])
            for r in groups[key]:
                args = (int(r["price_key"]),)
                expected = int(r["actual_rows"])
                plans = inspect_plans(db, args, expected)
                native = NAMES.index(plans[-1]["Node Type"])
                ident = {
                    "case_id": r["case_id"],
                    "seed": seed,
                    "power": power,
                    "ordered": ordered,
                    "target_pct": r["target_pct"],
                    "rows": expected,
                }
                runs = {p: [] for p in POLICIES}
                order = list(POLICIES)
                for rep in range(1 - WARMUPS, REPEATS + 1):
                    rng.shuffle(order)
                    for position, policy in enumerate(order, 1):
                        stats = run_one(
                            db,
                            model,
                            policy,
                            args,
                            ordered,
                            expected,
                            native,
                            threshold,
                        )
                        if rep > 0:
                            runs[policy].append(stats)
                            rec = dict(**ident, repeat=rep, position=position, **stats)
                            if writer is None:
                                writer = csv_writer(raw, rec)
                            writer.writerow(rec)
                # Check warm-cache conditions separately. Reads are not observed
                # directly during SELECT, so this is a spot check only.
                after = inspect_plans(db, args, expected)
                if any(
                    a["Node Type"] != b["Node Type"]
                    or a["Total Cost"] != b["Total Cost"]
                    for a, b in zip(plans, after)
                ):
                    raise RuntimeError("Plans or costs changed during a case")
                for policy, values in runs.items():
                    if len({(v["chosen"], v["ml"]) for v in values}) != 1:
                        raise RuntimeError("Decision changed during a case")
                    cases.append(
                        dict(
                            **ident,
                            policy=policy,
                            chosen=values[0]["chosen"],
                            ml=values[0]["ml"],
                            original_native=r["native_choice"],
                            postcheck_reads=sum(p["Local Read Blocks"] for p in after),
                            **{
                                k: median(v[k] for v in values)
                                for k in values[0]
                                if k.endswith("_ms")
                            },
                        )
                    )
            db.execute("DROP TABLE pg_temp.jackets")
            raw.flush()
            print(
                f"{len(cases) // 4} cases finished | {(clock() - began) / 1e9:.0f}s elapsed",
                flush=True,
            )

    summary = summarize(cases)
    for filename, data in [("live_cases.csv", cases), ("live_summary.csv", summary)]:
        write_csv(out / filename, data)
    (out / "live_run.json").write_text(
        json.dumps(
            {
                "server": server,
                "sklearn": sklearn.__version__,
                "settings": SETTINGS,
                "threshold": threshold,
                "repeats": REPEATS,
                "warmups": WARMUPS,
                "summary": summary,
            },
            indent=2,
        )
    )
    print("Policy       Calls   Total ms    P95 ms   Mean acquisition ms")
    for r in summary:
        print(
            f"{r['policy']:11} {r['ml_calls']:5} {r['wall_sum_ms']:10.2f} {r['p95_ms']:9.3f} {r['mean_acquire_ms']:12.4f}"
        )
    for base in summary[:3]:
        saving = 100 * (1 - summary[-1]["wall_sum_ms"] / base["wall_sum_ms"])
        print(f"Selective savings vs {base['policy']}: {saving:+.2f}%")
    print("Cases with post-run buffer reads:", summary[0]["cache_flags"])
    print(
        "Native plans changed since collection:",
        sum(
            r["policy"] == "native" and r["chosen"] != r["original_native"]
            for r in cases
        ),
    )
    print("Saved to", out.resolve())
    return summary


def summarize(cases):
    """Aggregate the median latency of each query and policy."""
    # Sum case medians, just as in the replay. Component medians need not add up.
    summary = []
    for policy in POLICIES:
        policy_cases = [r for r in cases if r["policy"] == policy]
        times = [r["wall_ms"] for r in policy_cases]
        summary.append(
            {
                "policy": policy,
                "cases": len(policy_cases),
                "ml_calls": sum(r["ml"] for r in policy_cases),
                "wall_sum_ms": sum(times),
                "p95_ms": float(np.percentile(times, 95)),
                "mean_acquire_ms": mean(r["acquire_ms"] for r in policy_cases),
                "mean_decision_ms": mean(r["decision_ms"] for r in policy_cases),
                "cache_flags": sum(r["postcheck_reads"] > 0 for r in policy_cases),
            }
        )
    return summary
