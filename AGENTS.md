# AGENTS.md

Instructions for coding agents working on `boatrace_predictor`.

## Scope

This repository builds datasets, features, models, evaluation, inference, and later backtests from collector tables. Collector writes belong to the crawler.

## Database

- Use the read-only engine. Do not write collector tables.
- Do not write the live MySQL database from tests or experiments.
- Prefer SQLite fixtures in `tests/fixtures/sample_tables.py`.

## As-of rules

- v001 training default is `historical` / `exploratory`: stored past rows may be used when every fetch is after the race. Those races stay labeled `exploratory_bulk` and are not reported as pre-deadline reconstruction.
- `point_in_time` / `strict` remains available: keep a row only when `available_at_utc <= prediction_at_utc`.
- Live single-race `predict` and `predict-job` stay `point_in_time` unless a mode is set on the CLI.
- Prediction features use weather `phase=preview` only. Do not fill missing preview weather from result-phase weather.
- Do not fill missing pre-deadline odds from later prices.

## Honesty

Do not claim measured lift, real accuracy, generation-aware equipment performance, or live mini-PC inference from fixture runs. Synthetic tests prove wiring, schemas, and as-of exclusion.

## Checks

Run `uv run pytest` and `uv run ruff check src tests` before finishing a change.

## Docs

- Design: `documet/boatrace_predictor_design.md`
- Architecture: `docs/architecture.md`
- Features: `docs/features.md`
- Evaluation: `docs/evaluation.md`
- Leakage: `docs/data_leakage.md`
