"""Resolve each previous race version independently at the target cutoff."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.datasets.asof import complete_preview, ensure_datetime_column

SLOT = ["race_id", "entry_number"]
CANCELLED = ["cancelled", "canceled", "中止", "不成立"]


def _versions(tables: dict[str, pl.DataFrame], name: str) -> pl.DataFrame:
    fetches = ensure_datetime_column(tables["source_fetches"], "available_at_utc")
    times = fetches.select("available_at_utc", fetch_id="id").unique("fetch_id")
    return (
        tables[name]
        .join(times, on="fetch_id")
        .drop_nulls("available_at_utc")
        .sort("available_at_utc", "fetch_id")
    )


def _races(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    return tables["races"].select("stadium_number", "race_date", "race_number", race_id="id")


def bulk_finishes(tables: dict[str, pl.DataFrame], *, motor: bool = False) -> pl.DataFrame:
    programs = _versions(tables, "entry_programs").unique(SLOT, keep="last")
    results = _versions(tables, "race_results").unique("race_id", keep="last")
    fields = ["motor_id", "motor_number", "national_top_2_percent"] if motor else ["racer_number"]
    places = tables["entry_results"]
    optional = ["actual_course"] if "actual_course" in places.columns else []
    return (
        _races(tables)
        .join(programs.select(*SLOT, *fields), on="race_id")
        .join(results.select("race_id", "fetch_id", "result_status"), on="race_id")
        .join(
            places.select(*SLOT, "fetch_id", *optional, finish_place="place_code"),
            on=[*SLOT, "fetch_id"],
        )
    )


def past_entry_results(
    entries: pl.DataFrame, tables: dict[str, pl.DataFrame], *, identity: str = "racer_number"
) -> pl.DataFrame:
    required = ("entry_results", "race_results", "entry_programs", "source_fetches", "races")
    if any(name not in tables or tables[name].is_empty() for name in required):
        return pl.DataFrame()
    extra = ["national_top_2_percent"] if identity == "motor_id" else []
    programs = _versions(tables, "entry_programs").select(
        *SLOT, identity, "available_at_utc", *extra
    )
    targets = (
        entries.select(
            "stadium_number",
            identity,
            "prediction_at_utc",
            target_race_id="race_id",
            target_date="race_date",
            target_number="race_number",
        )
        .drop_nulls()
        .unique()
    )
    slots = programs.select(*SLOT, identity).unique().join(_races(tables), on="race_id")
    candidates = (
        targets.join(slots, on=["stadium_number", identity])
        .filter(
            (pl.col("race_id") != pl.col("target_race_id"))
            & (
                (pl.col("race_date") < pl.col("target_date"))
                | (
                    (pl.col("race_date") == pl.col("target_date"))
                    & (pl.col("race_number") < pl.col("target_number"))
                )
            )
        )
        .sort("prediction_at_utc")
    )

    def latest(frame: pl.DataFrame, versions: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
        return frame.join_asof(
            versions,
            by=keys,
            left_on="prediction_at_utc",
            right_on="available_at_utc",
            check_sortedness=False,
        ).drop("available_at_utc")

    assigned = latest(candidates, programs.rename({identity: "assigned"}), SLOT)
    assigned = assigned.filter(pl.col("assigned") == pl.col(identity))
    results = _versions(tables, "race_results").select(
        "race_id", "fetch_id", "available_at_utc", "result_status"
    )
    history = latest(assigned, results, ["race_id"]).filter(
        ~pl.col("result_status").fill_null("").is_in(CANCELLED)
    )
    if (
        identity == "racer_number"
        and "entry_previews" in tables
        and "exhibition_st" in tables["entry_previews"].columns
    ):
        previews = _versions(tables, "entry_previews")
        if {"exhibition_course", "exhibition_time_sec"} <= set(previews.columns):
            # As-of joins must not let a later placeholder hide a complete version.
            valid = complete_preview()
            previews = previews.filter(valid | ~valid.cum_max().over(SLOT))
        previews = previews.select(*SLOT, "exhibition_st", "available_at_utc")
        history = latest(history, previews, SLOT)
    places = tables["entry_results"].rename({"place_code": "finish_place"})
    return (
        history.join(places, on=[*SLOT, "fetch_id"])
        .filter(pl.col("finish_place").is_between(1, 6))
        .sort("race_date", "race_number")
    )
