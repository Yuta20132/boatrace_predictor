"""Point-in-time selection of versioned collector rows."""

from datetime import datetime

import polars as pl


def parse_utc_datetime(value: object) -> datetime | None:
    """Parse a UTC timestamp from datetime or ISO-like text."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None) if value.tzinfo is not None else value
    text = str(value).strip()
    if not text:
        return None
    text = text.replace("T", " ").replace("Z", "")
    if "+" in text[10:]:
        text = text.split("+", 1)[0]
    if text.endswith(" UTC"):
        text = text[: -len(" UTC")]
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text[:26], fmt)
        except ValueError:
            continue
    raise ValueError(f"Unsupported datetime value: {value!r}")


def ensure_datetime_column(df: pl.DataFrame, column: str) -> pl.DataFrame:
    """Cast a timestamp column to naive UTC Datetime."""
    if column not in df.columns or df.height == 0:
        if column in df.columns and df.schema[column] != pl.Datetime:
            return df.with_columns(pl.col(column).cast(pl.Datetime, strict=False))
        return df
    dtype = df.schema[column]
    if dtype == pl.Datetime:
        return df.with_columns(pl.col(column).dt.replace_time_zone(None))
    if dtype == pl.Date:
        return df.with_columns(pl.col(column).cast(pl.Datetime))
    parsed = [parse_utc_datetime(v) for v in df[column].to_list()]
    return df.with_columns(pl.Series(column, parsed, dtype=pl.Datetime))


def select_latest_as_of(
    history: pl.DataFrame,
    fetches: pl.DataFrame,
    keys: list[str],
    prediction_times: pl.DataFrame,
) -> pl.DataFrame:
    """Keep the latest history row available at each race prediction time.

    Availability uses ``source_fetches.available_at_utc <= prediction_at_utc``.
    Ties on availability time are broken by larger ``fetch_id``.
    Unpublished fetches (NULL available_at) are ignored.
    """
    if history.height == 0:
        return history

    fetch_cols = fetches.select(
        pl.col("id").alias("fetch_id"),
        pl.col("available_at_utc"),
    )
    fetch_cols = ensure_datetime_column(fetch_cols, "available_at_utc")
    times = ensure_datetime_column(
        prediction_times.select("race_id", "prediction_at_utc"),
        "prediction_at_utc",
    )
    history = (
        ensure_datetime_column(history, "available_at_utc")
        if "available_at_utc" in history.columns
        else history
    )

    joined = history.join(fetch_cols, on="fetch_id", how="inner")
    joined = joined.join(times, on="race_id", how="inner")
    eligible = joined.filter(
        pl.col("available_at_utc").is_not_null()
        & pl.col("prediction_at_utc").is_not_null()
        & (pl.col("available_at_utc") <= pl.col("prediction_at_utc"))
    )
    if eligible.height == 0:
        return history.head(0)

    return (
        eligible.sort(["available_at_utc", "fetch_id"])
        .unique(subset=keys, keep="last", maintain_order=True)
        .drop([c for c in ("available_at_utc",) if c in eligible.columns])
    )
