"""Evaluate the frozen policy using held-out scan timings."""

import json

import sklearn

from .config import FEATURES, NAMES, SETTINGS, SPLITS
from .dataset import require_split
from .replay import Replay
from .utils import write_csv


def evaluate(model, test, out, threshold):
    """Replay the held-out policies at a fixed threshold."""
    require_split(test, "test")
    replay = Replay(model, test)
    never = replay.score("never")
    selective = replay.score("selective", threshold)
    summary = [never, replay.score("always"), selective]
    out.mkdir()
    print(f"Frozen threshold {threshold} | {len(test)} held-out cases")
    replay.display(summary)
    write_csv(out / "test_summary.csv", summary)
    details = []
    for i, row in enumerate(test):
        call = bool(replay.ratio[i] < threshold)
        pg, tree = replay.pg[i], replay.predicted[i]
        chosen = tree if call else pg
        times = replay.times[i]
        details.append(
            {
                "case_id": row["case_id"],
                "seed": row["seed"],
                "ordered": row["ordered"],
                "power": row["power"],
                "target_pct": row["target_pct"],
                "ratio": replay.ratio[i],
                "call": int(call),
                "pg": NAMES[pg],
                "tree": NAMES[tree],
                "selective": NAMES[chosen],
                "best_ms": replay.best[i],
                "pg_ms": times[pg],
                "tree_ms": times[tree],
                "selective_ms": times[chosen],
                "inference_ms": replay.inference[i],
                "selective_score_ms": times[chosen]
                + (replay.inference[i] if call else 0),
            }
        )
    write_csv(out / "test_cases.csv", details)
    gap = never["score_ms"] - selective["score_ms"]
    print(
        f"Selective savings vs never: {100 * gap / never['score_ms']:.2f}% "
        f"({gap * 1000 / len(test):.2f} microseconds/query)"
    )
    print("Replay excludes planning, cost acquisition and threshold checks.")
    run = {
        "settings": SETTINGS,
        "threshold": threshold,
        "sklearn": sklearn.__version__,
        "features": FEATURES,
        "seeds": SPLITS["test"],
        "policies": summary,
    }
    (out / "test_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    return summary
