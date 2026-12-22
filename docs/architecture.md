# Architecture

This note describes the code on current `master`. Later CLI, artifact, and Phase 6–9 work lives on separate pull requests and is not assumed merged here.

`boatrace_predictor` reads collector tables, builds a point-in-time dataset, generates table-only features, trains three conditional LightGBM models, emits 120 trifecta probabilities, and scores those probabilities. It does not write collector tables.

## Current pieces

| Area | Role |
|---|---|
| `repositories/` | Read-only queries for races, dataset snapshots, odds, and payouts |
| `datasets/` | Deadline resolution, as-of joins, labels, splits, validation |
| `features/` | Shared train/inference feature builder with no DB access |
| `models/finish_order/` | Conditional first/second/third models and trifecta combination |
| `training/` | Sample construction, train, save, load |
| `inference/` | Load saved models and emit 120 probabilities |
| `evaluation/` | LogLoss, Brier, hit rates, same-race experiment comparison |
| `pipelines/build_dataset.py` | Dataset CLI pipeline |
| `pipelines/preflight.py` | Table, window, label, and as-of readiness without fitting models |
| `pipelines/train.py` | Train split fit and run artifacts |
| `cli.py` | `db-check`, `fetch-day`, `dataset`, `preflight`, `train`, `evaluate`, `backtest`, `predict`, `run` |

`train` uses the YAML date windows. If preflight finds no trainable labeled rows in the train window, `train` stops with that same report. `evaluate` writes accuracy metrics, a confirmed-payout settlement section, and a separate pre-deadline odds return section. `backtest` scores a saved run with confirmed payouts even when odds tables are empty.

## Data path

1. Resolve the prediction time from the deadline known at that time, five minutes before close by default.
2. Keep the latest collector row with `available_at_utc <= prediction_at_utc`. Ties use the larger `fetch_id`.
3. Join one row per race entry.
4. Build features from those rows.
5. Attach finish labels only for training and labeled evaluation.

v001 training defaults to historical / exploratory assembly of stored past rows and labels those races `exploratory_bulk`. Point-in-time / strict assembly remains available and is the live single-race prediction default.

## What fixtures can prove

SQLite fixtures can prove uniqueness, exclusion counts, as-of exclusion, 120 valid probabilities, odds as-of exclusion, and model reload. They cannot prove real accuracy, missing rates, or payouts.
