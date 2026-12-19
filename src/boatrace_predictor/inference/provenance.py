"""Prediction rows and provenance records for later tracing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import polars as pl

from boatrace_predictor.models.finish_order.trifecta import TrifectaProbability

PREDICTION_COLUMNS = [
    "race_id",
    "prediction_at_utc",
    "run_id",
    "first",
    "second",
    "third",
    "probability",
    "as_of_mode",
    "evaluation_kind",
]


@dataclass(frozen=True)
class PredictionProvenance:
    race_id: int | None
    stadium_number: int
    race_date: str
    race_number: int
    prediction_at_utc: str | None
    closed_at_utc: str | None
    started_at_utc: str
    finished_at_utc: str
    latency_seconds: float
    fetch_ids: list[int]
    model_run: str
    feature_schema: list[str]
    as_of_mode: str
    evaluation_kind: str | None
    delayed: bool
    missed_deadline: bool
    status: str
    failure_reason: str | None


def isoformat_utc(value: datetime | None) -> str | None:
    if value is None:
        return None
    naive = value.replace(tzinfo=None) if value.tzinfo is not None else value
    return naive.isoformat(sep=" ")


def prediction_frame(
    *,
    race_id: int,
    prediction_at_utc: datetime | None,
    run_id: str,
    rows: list[TrifectaProbability],
    as_of_mode: str,
    evaluation_kind: str | None,
) -> pl.DataFrame:
    records = [
        {
            "race_id": race_id,
            "prediction_at_utc": prediction_at_utc,
            "run_id": run_id,
            "first": row.first,
            "second": row.second,
            "third": row.third,
            "probability": row.probability,
            "as_of_mode": as_of_mode,
            "evaluation_kind": evaluation_kind,
        }
        for row in rows
    ]
    frame = pl.DataFrame(records)
    return frame.select(PREDICTION_COLUMNS)


def write_job_record(path: Path, provenance: PredictionProvenance) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(provenance), indent=2), encoding="utf-8")
