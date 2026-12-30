"""Cross-check on the two training seeds, then fit the final regression tree."""

import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.tree import DecisionTreeRegressor, export_text

from .config import FEATURES, NAMES, SETTINGS, SPLITS, TARGETS
from .dataset import require_split


def train(training_rows, out):
    """Fit on the training split only. The same fitted tree serves later stages."""
    require_split(training_rows, "train")
    df = pd.DataFrame(training_rows)
    scans = np.asarray(NAMES)
    X = df[FEATURES].to_numpy(dtype=float)
    y = df[TARGETS].to_numpy(dtype=float)
    if not (np.isfinite(X).all() and np.isfinite(y).all() and (y > 0).all()):
        raise ValueError("Invalid features or timings.")

    # For a training-only diagnostic, fit on seed 11 and predict seed 22,
    # then reverse. No query is used to train its own prediction.
    preds = np.empty_like(y)
    for seed in map(str, SPLITS["train"]):
        held = df.seed.eq(seed).to_numpy()
        tree = DecisionTreeRegressor(**SETTINGS).fit(X[~held], y[~held])
        preds[held] = tree.predict(X[held])

    # Compare choices using the forced scan medians recorded on the laptop.
    native = pd.Index(scans).get_indexer(df.native_choice)
    if (native < 0).any():
        raise ValueError("Unrecognised native plan")
    choice = preds.argmin(axis=1)
    best = y.min(axis=1)
    rows = np.arange(len(df))
    pred_time, pg_time = y[rows, choice], y[rows, native]
    results = df[
        ["case_id", "seed", "power", "ordered", "target_pct", "native_choice"]
    ].copy()
    for j, label in enumerate(TARGETS):
        results["predicted_" + label] = preds[:, j]
        results[label] = y[:, j]
    results["tree_choice"] = scans[choice]
    results["tree_selected_ms"] = pred_time
    results["pg_selected_ms"] = pg_time
    results["best_ms"] = best
    print("Training seeds only | predictions made on the opposite seed")
    for name, times in [
        ("PostgreSQL", pg_time),
        ("Tree", pred_time),
        ("Fastest measured", best),
    ]:
        print(
            f"{name}: {(times == best).sum()}/{len(df)} fastest | sum {times.sum():.4f} ms"
        )
    print(
        f"Potential execution savings: {100 * (1 - pred_time.sum() / pg_time.sum()):.2f}%"
    )
    print("Excludes planning, inference and candidate acquisition.")
    for seed in map(str, SPLITS["train"]):
        mask = df.seed.eq(seed).to_numpy()
        print(
            f"Seed {seed}: PostgreSQL {pg_time[mask].sum():.4f}, tree {pred_time[mask].sum():.4f} ms"
        )

    # Fit the final model using all 168 training cases.
    final = DecisionTreeRegressor(**SETTINGS).fit(X, y)
    out.mkdir()
    joblib.dump(final, out / "scan_tree.joblib")
    results.to_csv(out / "training_diagnostics.csv", index=False)
    (out / "tree.txt").write_text(
        export_text(final, feature_names=FEATURES, decimals=6), encoding="utf-8"
    )
    (out / "model_info.json").write_text(
        json.dumps(
            {
                "settings": SETTINGS,
                "features": FEATURES,
                "targets": TARGETS,
                "sklearn": sklearn.__version__,
                "training_cases": len(df),
                "training_seeds": SPLITS["train"],
                "diagnostic": "leave one training seed out",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Final model: depth {final.get_depth()}, {final.get_n_leaves()} leaves")
    print("Saved to", out.resolve())
    return final
