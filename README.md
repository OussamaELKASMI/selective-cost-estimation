# Lightweight Learned Cost Estimation Under Data Skew

Preliminary master's research on PostgreSQL scan selection.

**Research question.** Can a small regression tree improve scan choices under skew while saving enough execution time to cover the cost of using it?

On 252 held-out queries, selective prediction chose a fastest measured scan 186 times, compared with 157 for PostgreSQL. It used the tree on 53 queries. The original replay score improved by **2.51%**. Native PostgreSQL had the lowest total client latency in **all six live runs**.

## Reproduce the experiment

The default command trains from the included [reference dataset](results/reference/dataset/) and runs a held-out replay offline. No database or saved model is needed.

The original system ran Windows, Python 3.14.0, PostgreSQL 18.3 and psycopg 3.3.11. The environment below uses the recorded scikit-learn 1.9.1 with the other pins from the project environment. Use a new environment for installation. If you already have a working environment, activate it and skip installation.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python experiment.py
python -m unittest discover -v
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`. The reference platform was Windows.

| Command | Operation | PostgreSQL |
|---|---|---|
| `python experiment.py` | Refit the tree and replay the test split with threshold 1.15 | No |
| `python experiment.py --recalibrate` | Measure inference and sweep thresholds on validation only | No |
| `python experiment.py --fresh` | Collect all 504 cases, check cache conditions, train and replay the new dataset | Yes |
| `python experiment.py --live` | Recreate the reference test queries and time all four policies | Yes |
| `python experiment.py --pilot initial` | Repeat the original fixed-price comparison with two warm-ups and 15 rounds | Yes |
| `python experiment.py --pilot warm-cache` | Repeat the 64 MB pilot with five warm-ups and 30 rounds | Yes |

Every invocation writes to a new `results/generated/<timestamp>/` directory. Recalibration leaves the frozen threshold unchanged. Fresh data never becomes the default input. The original optional scale checks are available through `--fresh --rows 100000` or `--fresh --rows 500000`. These collect data only and fall outside the reference study.

### Database configuration

Use an existing database and a role with permission to create temporary tables. The connection defaults are `PGHOST=localhost`, `PGPORT=5432`, `PGDATABASE=cost_estimation` and `PGUSER=postgres`. Override them with environment variables as needed. The client prompts for a password unless `PGPASSWORD` is set. Keep credentials out of source files and logs.

Use PostgreSQL 18.3 to match the study. Automatic statement preparation is disabled. Planner switches are transaction-local and the tables disappear at disconnect. Use a quiet machine and record its power mode when comparing latency.

## Experimental design

A range predicate can return very different fractions of a table under skew. Physical ordering also changes the cost of visiting qualifying rows. The study varies both factors while holding the target row count constant across matched queries.

![Pilot price histograms for uniform, moderate and high skew](figures/data_skew.png)

The figure shows the integer-price pilot. The main study uses a finer fixed-point scale to isolate exact row counts.

- Each temporary table has 30,000 jackets with an integer identifier, a price and a 64-character description. PostgreSQL generates prices as `floor(U^p × 10^15)` using seeded uniform draws and powers 1, 2 and 4.
- Rows are inserted in identifier order or sorted by price and identifier. Each table receives a B-tree price index and an `ANALYZE`.
- The predicate `price < cutoff` targets 0.05, 0.1, 0.5, 1, 2, 5, 10, 15, 20, 30, 40, 50, 60 and 80 percent. The first excluded price defines the cutoff. A tie at the boundary stops collection.
- Three distributions × two layouts × 14 selectivities × six seeds give **504 cases**. Each round runs Sequential Scan, Index Scan and Bitmap Heap Scan in shuffled order. The order seed is 916.
- Each case has five warm-ups and 30 measured rounds. The 45,360 recorded executions use `EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON)`. The unrestricted plan is recorded separately. The collector checks scan types, row counts and local reads with 64 MB of temporary buffers. All reference cases had zero measured local reads.

### Model and validation

| Partition | Seeds | Cases | Purpose |
|---|---|---:|---|
| Training | 11, 22 | 168 | Cross-seed diagnostics and final fit |
| Validation | 33 | 84 | Select the threshold |
| Test | 44, 55, 66 | 252 | Held-out replay and live measurement |

A multi-output `DecisionTreeRegressor(max_depth=5, min_samples_leaf=6, random_state=916)` predicts the three median execution times. Inputs are estimated row fraction, the three planner costs in scan order and a layout indicator. The training diagnostic fits on each training seed and predicts the other. The final tree uses both training seeds and has depth 5 and 18 leaves.

For sorted candidate costs C₁ ≤ C₂ ≤ C₃, Selective ML calls the tree when **C₂ / C₁ < 1.15**. Validation compares 21 thresholds with always and never predicting. The score sums selected scan medians and applicable median prediction times. Fewer calls break score ties. The original [threshold sweep](results/reference/calibration/threshold_sweep.csv) selected 1.15.

### Policies and timing

| Policy | Replay | Live |
|---|---|---|
| Native | Recorded native plan (`never`) | Direct query |
| Cost Only | Outside the original replay | Acquire three costs and choose the minimum |
| Always ML | Minimum predicted runtime | Acquire costs and use the tree |
| Selective ML | Predict below threshold, otherwise retain the native plan | Predict below threshold, otherwise choose the cheapest candidate |

Replay times one prediction and its minimum selection per query over 51 shuffled rounds after warm-up. Only calls requested by each policy contribute inference time. Planning, candidate acquisition and the threshold check are excluded.

Live measurements include candidate acquisition for non-native policies, decision time, planner changes, query execution, fetching and decoding all rows, and restoring defaults. Each case pairs all four policies in shuffled rounds. Plan checks occur outside timing. Post-run buffer checks are spot checks. Totals sum per-case median wall times. Component medians need not sum to the wall-time median.

## Reference results

### Held-out replay

| Policy | Fastest selections | Calls | Scan (ms) | Inference (ms) | Score (ms) |
|---|---:|---:|---:|---:|---:|
| Native | 157/252 | 0 | 189.8320 | 0 | 189.8320 |
| Always ML | 228/252 | 252 | 178.0765 | 18.8412 | 196.9177 |
| Selective ML | 186/252 | 53 | 181.0995 | 3.9613 | 185.0608 |

A selection counts as fastest if its median equals the minimum, including ties. The [recorded scores](results/reference/replay/test_summary.csv) give 100 × (1 − 185.0608 / 189.8320) = **2.51%** savings. Always ML selected a fastest scan most often, but its inference time exceeded the scan savings.

### Live client latency

Sum of 252 case medians in milliseconds, rounded to two decimals. Each run contains 30,240 timed queries. The [original latency figure](figures/live_latency.pdf) corresponds to the first run.

| Run on 2026-12-28 | Native | Cost Only | Always ML | Selective ML |
|---|---:|---:|---:|---:|
| 12:29:42 | 1454.59 | 1823.39 | 1947.01 | 1844.84 |
| 12:53:40 | 864.05 | 1021.80 | 1087.32 | 1040.94 |
| 12:59:23 | 1250.85 | 1563.10 | 1642.54 | 1580.16 |
| 13:04:44 | 869.03 | 1024.41 | 1087.34 | 1042.66 |
| 13:10:24 | 1237.84 | 1544.94 | 1627.72 | 1561.53 |
| 13:16:14 | 875.96 | 1029.07 | 1086.92 | 1046.22 |

Even Cost Only incurred more latency than Native in every run. The extra client requests needed to obtain alternatives are a practical obstacle for this implementation. The [live records](results/reference/live/) do not identify the power mode of each run. No power-mode effects are inferred.

## Reproducibility and limitations

The tests check file hashes, partitions, raw medians, tree structure, individual selections, validation scores and live summaries. Historical scoring tests use the archived inference timings with newly fitted model predictions. Normal execution measures inference again, so both savings and a new calibration can vary. The selection checks passed with scikit-learn 1.9.1 and 1.10.0.

The workload covers one synthetic table, one range predicate, known layouts and warm temporary buffers on one machine. It excludes joins, cold-cache operation and concurrent workloads. The live results describe a client-side prototype. Future work could evaluate planner-integrated cost acquisition and repeat the study on larger relational workloads.

## Repository guide

- [experiment.py](experiment.py) handles command-line modes. [src/](src/) contains the shared configuration, collection, model, replay, benchmarking and plotting code.
- [results/](results/README.md) explains the preserved pilot and reference artifacts. The [manifest](results/manifest.csv) maps original paths to current paths and SHA-256 digests.
- [figures/](figures/) contains the original figures. [tests/](tests/) contains the offline verification suite.
