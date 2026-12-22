"""Read-only odds and payout snapshots. Missing tables return empty frames."""

from __future__ import annotations

import json
from typing import Any

import polars as pl
from sqlalchemy import inspect
from sqlalchemy.engine import Engine

from boatrace_predictor.repositories.frames import fetch_frame

ODDS_SCHEMA = {
    "race_id": pl.Int64,
    "fetch_id": pl.Int64,
    "first": pl.Int64,
    "second": pl.Int64,
    "third": pl.Int64,
    "odds": pl.Float64,
}
PAYOUT_SCHEMA = {
    "race_id": pl.Int64,
    "first": pl.Int64,
    "second": pl.Int64,
    "third": pl.Int64,
    "payout_yen": pl.Float64,
}
REFUND_SCHEMA = {
    "race_id": pl.Int64,
    "refund_yen": pl.Float64,
    "refund_entries": pl.String,
}
FETCHES_SCHEMA = {
    "id": pl.Int64,
    "source_kind": pl.String,
    "available_at_utc": pl.Datetime,
    "fetched_at_utc": pl.Datetime,
}


def _table_columns(inspector: object, table: str) -> set[str]:
    if not inspector.has_table(table):
        return set()
    return {column["name"] for column in inspector.get_columns(table)}


def parse_trifecta_combination(value: object) -> tuple[int, int, int] | None:
    """Parse a stored trifecta combination into three distinct boat numbers."""
    if value is None:
        return None
    digits = [int(char) for char in str(value) if char.isdigit()]
    if len(digits) != 3 or len(set(digits)) != 3:
        return None
    if any(boat < 1 or boat > 6 for boat in digits):
        return None
    return (digits[0], digits[1], digits[2])


def parse_refund_entries(value: object) -> list[int]:
    """Parse refunded boat numbers from JSON text or a sequence."""
    if value is None:
        return []
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return []
    if not isinstance(value, (list, tuple)):
        return []
    boats: list[int] = []
    for item in value:
        try:
            boat = int(item)
        except (TypeError, ValueError):
            continue
        if 1 <= boat <= 6:
            boats.append(boat)
    return boats


def _latest_fetch_rows(frame: pl.DataFrame) -> pl.DataFrame:
    if frame.height == 0 or "fetch_id" not in frame.columns:
        return frame
    latest = (
        frame.group_by("race_id")
        .agg(pl.col("fetch_id").max().alias("fetch_id"))
    )
    return frame.join(latest, on=["race_id", "fetch_id"], how="inner")


class OddsRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def fetch_odds(self, race_ids: list[int]) -> pl.DataFrame:
        if not race_ids:
            return pl.DataFrame(schema=ODDS_SCHEMA)
        inspector = inspect(self._engine)
        if inspector.has_table("trifecta_odds"):
            return self._fetch_live_odds(race_ids, inspector)
        if inspector.has_table("odds_trifecta"):
            return fetch_frame(
                self._engine,
                """
                SELECT race_id, fetch_id, first, second, third, odds
                FROM odds_trifecta
                WHERE race_id IN :race_ids
                """,
                ODDS_SCHEMA,
                {"race_ids": race_ids},
                expanding=("race_ids",),
            )
        return pl.DataFrame(schema=ODDS_SCHEMA)

    def fetch_payouts(self, race_ids: list[int]) -> pl.DataFrame:
        if not race_ids:
            return pl.DataFrame(schema=PAYOUT_SCHEMA)
        inspector = inspect(self._engine)
        if inspector.has_table("payouts"):
            return self._fetch_live_payouts(race_ids)
        if inspector.has_table("payouts_trifecta"):
            return fetch_frame(
                self._engine,
                """
                SELECT race_id, first, second, third, payout_yen
                FROM payouts_trifecta
                WHERE race_id IN :race_ids
                """,
                PAYOUT_SCHEMA,
                {"race_ids": race_ids},
                expanding=("race_ids",),
            )
        return pl.DataFrame(schema=PAYOUT_SCHEMA)

    def fetch_refunds(self, race_ids: list[int]) -> pl.DataFrame:
        if not race_ids:
            return pl.DataFrame(schema=REFUND_SCHEMA)
        inspector = inspect(self._engine)
        result_columns = _table_columns(inspector, "race_results")
        if "refund_entries" in result_columns:
            return self._fetch_live_refunds(race_ids)
        if inspector.has_table("refunds"):
            frame = fetch_frame(
                self._engine,
                """
                SELECT race_id, refund_yen
                FROM refunds
                WHERE race_id IN :race_ids
                """,
                {"race_id": pl.Int64, "refund_yen": pl.Float64},
                {"race_ids": race_ids},
                expanding=("race_ids",),
            )
            if frame.height == 0:
                return pl.DataFrame(schema=REFUND_SCHEMA)
            return frame.with_columns(pl.lit(None).cast(pl.String).alias("refund_entries")).select(
                list(REFUND_SCHEMA)
            )
        return pl.DataFrame(schema=REFUND_SCHEMA)

    def fetch_fetches(self, fetch_ids: list[int]) -> pl.DataFrame:
        if not fetch_ids or not inspect(self._engine).has_table("source_fetches"):
            return pl.DataFrame(schema=FETCHES_SCHEMA)
        return fetch_frame(
            self._engine,
            """
            SELECT id, source_kind, available_at_utc, fetched_at_utc
            FROM source_fetches
            WHERE id IN :fetch_ids
            """,
            FETCHES_SCHEMA,
            {"fetch_ids": fetch_ids},
            expanding=("fetch_ids",),
        )

    def _fetch_live_odds(self, race_ids: list[int], inspector: object) -> pl.DataFrame:
        snapshot_columns = _table_columns(inspector, "odds_snapshots")
        params: dict[str, Any] = {"race_ids": race_ids}
        if snapshot_columns:
            filters = ["t.race_id IN :race_ids", "t.odds IS NOT NULL"]
            if "page_kind" in snapshot_columns:
                filters.append("(s.page_kind IS NULL OR s.page_kind = 'odds3t')")
            if "is_closing" in snapshot_columns:
                # Closing and unknown snapshots are not the prediction-time observation.
                filters.append("s.is_closing = 0")
            sql = f"""
                SELECT
                    t.race_id,
                    t.fetch_id,
                    t.first_entry AS first_entry,
                    t.second_entry AS second_entry,
                    t.third_entry AS third_entry,
                    t.odds
                FROM trifecta_odds AS t
                INNER JOIN odds_snapshots AS s
                    ON s.race_id = t.race_id AND s.fetch_id = t.fetch_id
                WHERE {" AND ".join(filters)}
            """
        else:
            sql = """
                SELECT
                    race_id,
                    fetch_id,
                    first_entry,
                    second_entry,
                    third_entry,
                    odds
                FROM trifecta_odds
                WHERE race_id IN :race_ids
                  AND odds IS NOT NULL
            """
        frame = fetch_frame(
            self._engine,
            sql,
            {
                "race_id": pl.Int64,
                "fetch_id": pl.Int64,
                "first_entry": pl.Int64,
                "second_entry": pl.Int64,
                "third_entry": pl.Int64,
                "odds": pl.Float64,
            },
            params,
            expanding=("race_ids",),
        )
        if frame.height == 0:
            return pl.DataFrame(schema=ODDS_SCHEMA)
        return frame.rename(
            {
                "first_entry": "first",
                "second_entry": "second",
                "third_entry": "third",
            }
        ).select(list(ODDS_SCHEMA))

    def _fetch_live_payouts(self, race_ids: list[int]) -> pl.DataFrame:
        raw = fetch_frame(
            self._engine,
            """
            SELECT race_id, fetch_id, combination, amount_yen, label
            FROM payouts
            WHERE race_id IN :race_ids
              AND bet_type = 'trifecta'
            """,
            {
                "race_id": pl.Int64,
                "fetch_id": pl.Int64,
                "combination": pl.String,
                "amount_yen": pl.Float64,
                "label": pl.String,
            },
            {"race_ids": race_ids},
            expanding=("race_ids",),
        )
        latest = _latest_fetch_rows(raw)
        rows = []
        for row in latest.iter_rows(named=True):
            combo = parse_trifecta_combination(row.get("combination"))
            amount = row.get("amount_yen")
            if combo is None or amount is None:
                continue
            rows.append(
                {
                    "race_id": int(row["race_id"]),
                    "first": combo[0],
                    "second": combo[1],
                    "third": combo[2],
                    "payout_yen": float(amount),
                }
            )
        if not rows:
            return pl.DataFrame(schema=PAYOUT_SCHEMA)
        return pl.DataFrame(rows, schema=PAYOUT_SCHEMA)

    def _fetch_live_refunds(self, race_ids: list[int]) -> pl.DataFrame:
        raw = fetch_frame(
            self._engine,
            """
            SELECT race_id, fetch_id, refund_entries
            FROM race_results
            WHERE race_id IN :race_ids
            """,
            {
                "race_id": pl.Int64,
                "fetch_id": pl.Int64,
                "refund_entries": pl.String,
            },
            {"race_ids": race_ids},
            expanding=("race_ids",),
        )
        latest = _latest_fetch_rows(raw)
        rows = []
        for row in latest.iter_rows(named=True):
            boats = parse_refund_entries(row.get("refund_entries"))
            if not boats:
                continue
            rows.append(
                {
                    "race_id": int(row["race_id"]),
                    "refund_yen": None,
                    "refund_entries": json.dumps(boats),
                }
            )
        if not rows:
            return pl.DataFrame(schema=REFUND_SCHEMA)
        return pl.DataFrame(rows, schema=REFUND_SCHEMA)
