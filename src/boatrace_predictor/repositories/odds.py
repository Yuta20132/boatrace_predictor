"""Read-only odds and payout snapshots. Missing tables return empty frames."""

from __future__ import annotations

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
REFUND_SCHEMA = {"race_id": pl.Int64, "refund_yen": pl.Float64}


class OddsRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def fetch_odds(self, race_ids: list[int]) -> pl.DataFrame:
        if not race_ids or not inspect(self._engine).has_table("odds_trifecta"):
            return pl.DataFrame(schema=ODDS_SCHEMA)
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

    def fetch_payouts(self, race_ids: list[int]) -> pl.DataFrame:
        if not race_ids or not inspect(self._engine).has_table("payouts_trifecta"):
            return pl.DataFrame(schema=PAYOUT_SCHEMA)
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

    def fetch_refunds(self, race_ids: list[int]) -> pl.DataFrame:
        if not race_ids or not inspect(self._engine).has_table("refunds"):
            return pl.DataFrame(schema=REFUND_SCHEMA)
        return fetch_frame(
            self._engine,
            """
            SELECT race_id, refund_yen
            FROM refunds
            WHERE race_id IN :race_ids
            """,
            REFUND_SCHEMA,
            {"race_ids": race_ids},
            expanding=("race_ids",),
        )
