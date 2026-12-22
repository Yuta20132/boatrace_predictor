"""Motor performance relative to each past driver's national top-two rate."""

from datetime import date

import polars as pl

from boatrace_predictor.features.asof_history import CANCELLED, bulk_finishes, past_entry_results
from boatrace_predictor.features.schema import MOTOR_HISTORY_COLUMNS

# Fleet change dates are for retrospective Omura analysis only. Sources in docs/features.md.
OMURA_STARTS = (
    date(2021, 7, 1),
    date(2022, 6, 30),
    date(2023, 6, 20),
    date(2024, 6, 19),
    date(2025, 6, 22),
    date(2026, 5, 24),
)
KEYS = ["stadium_number", "_motor"]
WINDOW = 20


def _bulk_key() -> pl.Expr:
    day = pl.col("race_date")
    start = pl.max_horizontal(
        pl.when(day >= boundary).then(pl.lit(boundary)) for boundary in OMURA_STARTS
    )
    fleet = (
        (pl.col("stadium_number") == 24)
        & (day <= date(2026, 11, 30))
        & (pl.col("motor_number") > 0)
    )
    return (
        pl.when(pl.col("motor_id") > 0)
        .then(pl.concat_str(pl.lit("id:"), "motor_id"))
        .when(fleet)
        .then(pl.concat_str(start, "motor_number", separator="/"))
        .alias("_motor")
    )


def _scores(frame: pl.DataFrame) -> pl.DataFrame:
    hit = (pl.col("finish_place") <= 2).cast(pl.Float64)
    ability = pl.col("national_top_2_percent")
    return frame.with_columns(
        hit=hit, residual=pl.when(ability.is_between(0, 100)).then(hit - ability / 100)
    )


def previous_day_motor(entries: pl.DataFrame, finishes: pl.DataFrame) -> pl.DataFrame:
    if set(entries["as_of_mode"].unique()) != {"exploratory"}:
        raise ValueError("previous-day motor results require exploratory mode")
    past = (
        finishes.filter(
            pl.col("finish_place").is_between(1, 6)
            & ~pl.col("result_status").fill_null("").is_in(CANCELLED)
        )
        .with_columns(_bulk_key())
        .drop_nulls("_motor")
    )
    daily = (
        _scores(past)
        .sort(*KEYS, "race_date", "race_number")
        .with_columns(
            motor_top2_rate_20=pl.col("hit").rolling_mean(WINDOW, min_samples=1).over(KEYS),
            motor_adjusted_top2_20=pl.col("residual")
            .rolling_mean(WINDOW, min_samples=1)
            .over(KEYS),
        )
        .select(*KEYS, "race_date", *MOTOR_HISTORY_COLUMNS)
        .unique([*KEYS, "race_date"], keep="last")
        .sort("race_date")
    )
    return (
        entries.with_columns(_bulk_key())
        .sort("race_date")
        .join_asof(
            daily, by=KEYS, on="race_date", allow_exact_matches=False, check_sortedness=False
        )
        .drop("_motor")
        .sort("race_id", "entry_number")
    )


def add_motor_history_features(
    entries: pl.DataFrame, tables: dict[str, pl.DataFrame] | None
) -> pl.DataFrame:
    work = entries.drop(MOTOR_HISTORY_COLUMNS, strict=False)
    empty = work.with_columns(
        pl.lit(None, dtype=pl.Float64).alias(c) for c in MOTOR_HISTORY_COLUMNS
    )
    if tables is None or "motor_id" not in work.columns:
        return empty
    if set(work["as_of_mode"].unique()) == {"exploratory"}:
        return previous_day_motor(work, bulk_finishes(tables, motor=True))
    known = work.filter(pl.col("motor_id") > 0)
    if known.is_empty():
        return empty
    history = past_entry_results(known, tables, identity="motor_id")
    if not history.height:
        return empty
    stats = (
        _scores(history)
        .group_by("target_race_id", "motor_id")
        .agg(
            motor_top2_rate_20=pl.col("hit").tail(WINDOW).mean(),
            motor_adjusted_top2_20=pl.col("residual").tail(WINDOW).mean(),
        )
    )
    return work.join(
        stats.rename({"target_race_id": "race_id"}), on=["race_id", "motor_id"], how="left"
    )
