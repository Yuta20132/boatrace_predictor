"""Time cuts for auxiliary models used by later rows."""

from __future__ import annotations

from datetime import date

import polars as pl


class AuxiliaryTimeCutError(ValueError):
    """Raised when a row would use an auxiliary model trained on its own period."""


def _as_date(value: object) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def period_end_before(rows: pl.DataFrame, cutoff: date) -> pl.DataFrame:
    if rows.height == 0 or "race_date" not in rows.columns:
        return rows
    kept = [_as_date(value) < cutoff for value in rows["race_date"].to_list()]
    return rows.filter(pl.Series(kept))


def rows_after_training(rows: pl.DataFrame, model_train_end: date) -> pl.DataFrame:
    if rows.height == 0 or "race_date" not in rows.columns:
        return rows
    kept = [_as_date(value) > model_train_end for value in rows["race_date"].to_list()]
    return rows.filter(pl.Series(kept))


def require_trained_before(model_train_end: date, row_date: date) -> None:
    if row_date <= model_train_end:
        raise AuxiliaryTimeCutError(
            f"auxiliary model trained through {model_train_end} cannot score {row_date}"
        )


def attach_auxiliary_scores(
    rows: pl.DataFrame,
    scores: pl.DataFrame,
    *,
    model_train_end: date,
    score_columns: list[str],
) -> pl.DataFrame:
    """Join auxiliary outputs only onto rows after the model training period."""
    if rows.height == 0:
        return rows
    allowed = rows_after_training(rows, model_train_end).select(
        [c for c in ("race_id", "entry_number") if c in rows.columns]
    )
    forbidden = rows.join(allowed, on=["race_id", "entry_number"], how="anti")
    if forbidden.height:
        raise AuxiliaryTimeCutError("downstream rows include the auxiliary training period")
    return rows.join(scores, on=["race_id", "entry_number"], how="left").select(
        rows.columns + [c for c in score_columns if c not in rows.columns]
    )
