# Research artifacts

[manifest.csv](manifest.csv) maps the 44 original results files and two top-level figures to their preserved locations. Paths are relative to the repository root. SHA-256 digests cover the original bytes. Blank power-mode fields indicate missing attribution. The six live directories retain their full recorded timestamps.

| Directory | Contents |
|---|---|
| [pilot/initial_scan_comparison](pilot/initial_scan_comparison/) | Fixed cutoff of 1,000, default buffers, 180 trials, summary and histogram |
| [pilot/warm_cache_comparison](pilot/warm_cache_comparison/) | Same cutoff with 64 MB buffers, 360 trials, summary and histogram |
| [reference/dataset](reference/dataset/) | Run metadata, 504 query cases and 45,360 forced scan trials |
| [reference/training](reference/training/) | Cross-seed predictions, model metadata, tree text and historical joblib artifact |
| [reference/calibration](reference/calibration/) | Validation predictions, sweep, selection metadata and tree text |
| [reference/replay](reference/replay/) | Held-out choices, original inference timings and aggregate scores |
| [reference/live](reference/live/) | Four policies per case, 30 repetitions, per-case medians, summaries and metadata for each run |

Join the main tables by `case_id`. A scan trial is identified by case, repeat and scan. A live trial also requires the run timestamp and uses policy in place of scan. Costs are planner units. Timing columns ending in `_ms` are milliseconds. The pilot uses separate integer prices and has no main-study case IDs.

The CLI refits from training rows and never loads the serialized model. Generated runs go to the Git-ignored `generated/` directory. A collection with incomplete metadata or local reads cannot enter the reference training pipeline.

Run `python -m unittest discover -v` from the repository root to check the archive and reproduce the recorded statistics.
