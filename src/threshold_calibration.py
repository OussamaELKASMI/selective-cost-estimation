"""Choose a threshold using the validation split alone."""

import json

import sklearn
from sklearn.tree import export_text

from .config import FEATURES, GRID, NAMES, SETTINGS, SPLITS, TARGETS
from .dataset import require_split
from .replay import Replay
from .utils import write_csv


def calibrate(model, validation, out):
    """Rank gates on validation data with fewer calls breaking score ties."""
    require_split(validation, "validation")
    replay = Replay(model, validation)
    never, always = replay.score("never"), replay.score("always")
    sweep = [replay.score("selective", threshold) for threshold in GRID]

    def rank(row):
        return row["score_ms"], row["calls"]

    gate = min(sweep, key=rank)
    winner = min([never, always] + sweep, key=rank)
    out.mkdir()
    write_csv(out / "threshold_sweep.csv", [never] + sweep + [always])
    write_csv(
        out / "validation_diagnostics.csv",
        [
            {
                "case_id": row["case_id"],
                "ratio": replay.ratio[i],
                "native": NAMES[replay.pg[i]],
                "tree": NAMES[replay.predicted[i]],
                "inference_ms": replay.inference[i],
                "native_scan_ms": replay.times[i, replay.pg[i]],
                "tree_scan_ms": replay.times[i, replay.predicted[i]],
                "gated_call": int(replay.ratio[i] < gate["threshold"]),
            }
            for i, row in enumerate(validation)
        ],
    )
    details = {
        "settings": SETTINGS,
        "sklearn": sklearn.__version__,
        "features": FEATURES,
        "targets": TARGETS,
        "train_seeds": SPLITS["train"],
        "validation_seed": SPLITS["validation"][0],
        "best_selective": gate,
        "selected": winner,
        "never": never,
        "always": always,
        "score_definition": "Scan medians plus prediction time, excluding planning and cost acquisition.",
    }
    (out / "calibration.json").write_text(
        json.dumps(details, indent=2), encoding="utf-8"
    )
    (out / "tree.txt").write_text(
        export_text(model, feature_names=FEATURES, decimals=6), encoding="utf-8"
    )
    print(f"Validation: {len(validation)} cases")
    replay.display([never, always, gate])
    print("Best selective threshold:", gate["threshold"])
    print("Lowest validation score:", winner["policy"])
    return gate["threshold"]
