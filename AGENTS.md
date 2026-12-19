# AGENTS.md

Instructions for coding agents working on `boatrace_predictor`.

## Scope

This repository builds datasets, features, models, evaluation, inference, and later backtests from collector tables. Collector writes belong to the crawler.

## Database

- Use the read-only engine. Do not write collector tables.
- Do not write the live MySQL database from tests or experiments.
- Prefer SQLite fixtures in `tests/fixtures/sample_tables.py`.

## As-of rules

- Keep `strict` as the default: `available_at_utc <= prediction_at_utc`.
- Prediction features use weather `phase=preview` only.
- Exploratory mode is an explicit opt-in and must stay labeled `exploratory_bulk`.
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
