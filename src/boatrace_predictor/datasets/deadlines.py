"""Resolve known deadlines and prediction timestamps."""

from datetime import datetime, timedelta

import polars as pl

from boatrace_predictor.datasets.asof import ensure_datetime_column, parse_utc_datetime
from boatrace_predictor.datasets.modes import AS_OF_MODE_EXPLORATORY, normalize_as_of_mode


def _program_versions(programs: pl.DataFrame, fetches: pl.DataFrame) -> pl.DataFrame:
    fetch_cols = fetches.select(
        pl.col("id").alias("fetch_id"),
        pl.col("available_at_utc"),
    )
    fetch_cols = ensure_datetime_column(fetch_cols, "available_at_utc")
    programs = ensure_datetime_column(programs, "closed_at_utc")
    joined = programs.join(fetch_cols, on="fetch_id", how="inner")
    return joined.filter(pl.col("available_at_utc").is_not_null()).sort(
        ["race_id", "available_at_utc", "fetch_id"]
    )


def _deadline_known_at(versions: list[dict[str, object]], at: datetime) -> datetime | None:
    known: datetime | None = None
    for row in versions:
        available = row["available_at_utc"]
        closed = row["closed_at_utc"]
        if not isinstance(available, datetime) or available > at:
            continue
        if isinstance(closed, datetime):
            known = closed
    return known


def resolve_prediction_times(
    races: pl.DataFrame,
    programs: pl.DataFrame,
    fetches: pl.DataFrame,
    minutes_before_deadline: int,
    as_of_mode: str = "strict",
) -> pl.DataFrame:
    """Compute prediction_at_utc from the deadline known at that prediction time.

    The race date is a JST calendar date. The deadline is already stored in UTC.
    Prediction time is the known deadline minus ``minutes_before_deadline``.
    The first published deadline is retained so later changes can be recorded.

    Strict mode leaves ``prediction_at_utc`` empty when no program version was
    available by the candidate prediction time. Exploratory mode may fall back
    to a later published deadline and marks that deadline as not known before
    the prediction time.
    """
    mode = normalize_as_of_mode(as_of_mode)
    empty_schema = {
        "race_id": pl.Int64,
        "prediction_at_utc": pl.Datetime,
        "closed_at_utc": pl.Datetime,
        "closed_at_utc_first": pl.Datetime,
        "deadline_changed": pl.Boolean,
        "deadline_known_before_prediction": pl.Boolean,
    }
    if races.height == 0:
        return pl.DataFrame(schema=empty_schema)

    versions = _program_versions(programs, fetches) if programs.height else programs.head(0)
    by_race: dict[int, list[dict[str, object]]] = {}
    if versions.height:
        for row in versions.iter_rows(named=True):
            race_id = int(row["race_id"])
            by_race.setdefault(race_id, []).append(
                {
                    "available_at_utc": parse_utc_datetime(row["available_at_utc"]),
                    "closed_at_utc": parse_utc_datetime(row["closed_at_utc"]),
                    "fetch_id": int(row["fetch_id"]),
                }
            )

    delta = timedelta(minutes=minutes_before_deadline)
    records: list[dict[str, object]] = []
    for race_id in races["id"].to_list():
        race_versions = by_race.get(int(race_id), [])
        first_deadline = None
        for row in race_versions:
            closed = row["closed_at_utc"]
            if isinstance(closed, datetime):
                first_deadline = closed
                break

        prediction_at: datetime | None = None
        known_deadline: datetime | None = None
        if race_versions and first_deadline is not None:
            candidate = first_deadline - delta
            for _ in range(8):
                known_deadline = _deadline_known_at(race_versions, candidate)
                if known_deadline is None:
                    break
                next_candidate = known_deadline - delta
                if next_candidate == candidate:
                    prediction_at = candidate
                    break
                candidate = next_candidate
            else:
                known_deadline = _deadline_known_at(race_versions, candidate)
                if known_deadline is not None:
                    prediction_at = known_deadline - delta

        deadline_known = prediction_at is not None
        if (
            prediction_at is None
            and mode == AS_OF_MODE_EXPLORATORY
            and race_versions
        ):
            latest_closed = None
            for row in race_versions:
                closed = row["closed_at_utc"]
                if isinstance(closed, datetime):
                    latest_closed = closed
            if latest_closed is not None:
                known_deadline = latest_closed
                prediction_at = latest_closed - delta
                deadline_known = False

        records.append(
            {
                "race_id": int(race_id),
                "prediction_at_utc": prediction_at,
                "closed_at_utc": known_deadline,
                "closed_at_utc_first": first_deadline,
                "deadline_changed": bool(
                    first_deadline is not None
                    and known_deadline is not None
                    and first_deadline != known_deadline
                ),
                "deadline_known_before_prediction": deadline_known,
            }
        )

    return pl.DataFrame(records).with_columns(
        pl.col("race_id").cast(pl.Int64),
        pl.col("prediction_at_utc").cast(pl.Datetime),
        pl.col("closed_at_utc").cast(pl.Datetime),
        pl.col("closed_at_utc_first").cast(pl.Datetime),
        pl.col("deadline_changed").cast(pl.Boolean),
        pl.col("deadline_known_before_prediction").cast(pl.Boolean),
    )
