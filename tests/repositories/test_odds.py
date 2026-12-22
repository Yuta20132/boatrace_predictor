"""Odds repository reads live collector table names. Fixture rows only."""

from datetime import datetime

import polars as pl
from sqlalchemy import create_engine, text

from boatrace_predictor.repositories.odds import (
    OddsRepository,
    parse_refund_entries,
    parse_trifecta_combination,
)
from tests.fixtures.sample_tables import write_tables_to_sqlite


def _live_odds_tables() -> dict[str, pl.DataFrame]:
    fetches = pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "source_kind": ["odds3t", "odds3t", "odds3t", "open_api"],
            "fetched_at_utc": [
                datetime(2026, 2, 1, 3, 20, 0),
                datetime(2026, 2, 1, 3, 40, 0),
                datetime(2026, 2, 1, 3, 20, 0),
                datetime(2026, 2, 1, 6, 0, 0),
            ],
            "available_at_utc": [
                datetime(2026, 2, 1, 3, 20, 0),
                datetime(2026, 2, 1, 3, 40, 0),
                datetime(2026, 2, 1, 3, 20, 0),
                datetime(2026, 2, 1, 6, 0, 0),
            ],
        }
    )
    snapshots = pl.DataFrame(
        {
            "race_id": [1, 1, 2],
            "fetch_id": [1, 2, 3],
            "source_updated_at_utc": [None, None, None],
            "is_closing": [0, 0, 1],
            "page_kind": ["odds3t", "odds3t", "odds3t"],
            "scheduled_at_utc": [None, None, None],
            "deadline_at_utc": [None, None, None],
        }
    )
    odds = pl.DataFrame(
        {
            "race_id": [1, 1, 2],
            "fetch_id": [1, 2, 3],
            "first_entry": [1, 1, 1],
            "second_entry": [2, 2, 2],
            "third_entry": [3, 3, 3],
            "odds": [12.0, 8.0, 5.0],
            "raw_odds": ["12.0", "8.0", "5.0"],
        }
    )
    payouts = pl.DataFrame(
        {
            "race_id": [1, 1],
            "fetch_id": [4, 4],
            "bet_type": ["trifecta", "win"],
            "item_index": [0, 0],
            "combination": ["1-2-3", "1"],
            "amount_yen": [1500, 180],
            "label": [None, None],
            "popularity": [1, 1],
        }
    )
    race_results = pl.DataFrame(
        {
            "race_id": [1, 2],
            "fetch_id": [4, 4],
            "result_status": ["confirmed", "confirmed"],
            "remarks": [None, None],
            "refund_entries": [None, "[6]"],
        }
    )
    return {
        "source_fetches": fetches,
        "odds_snapshots": snapshots,
        "trifecta_odds": odds,
        "payouts": payouts,
        "race_results": race_results,
    }


def test_parse_trifecta_combination_and_refunds() -> None:
    assert parse_trifecta_combination("1-2-3") == (1, 2, 3)
    assert parse_trifecta_combination("1=2=3") == (1, 2, 3)
    assert parse_trifecta_combination("11-2-3") is None
    assert parse_refund_entries("[6]") == [6]
    assert parse_refund_entries(None) == []


def test_live_odds_reader_skips_closing_and_later_is_kept_for_asof_filter() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, _live_odds_tables())
    repo = OddsRepository(engine)
    odds = repo.fetch_odds([1, 2])
    assert set(odds["fetch_id"].to_list()) == {1, 2}
    assert 5.0 not in odds["odds"].to_list()
    payouts = repo.fetch_payouts([1])
    assert payouts.height == 1
    assert payouts["first"][0] == 1
    assert payouts["payout_yen"][0] == 1500.0
    refunds = repo.fetch_refunds([1, 2])
    assert refunds.height == 1
    assert refunds["race_id"][0] == 2
    fetches = repo.fetch_fetches([1, 2])
    assert fetches.height == 2


def test_empty_live_odds_tables_do_not_use_confirmed_payouts_as_odds() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    tables = _live_odds_tables()
    tables["odds_snapshots"] = tables["odds_snapshots"].head(0)
    tables["trifecta_odds"] = tables["trifecta_odds"].head(0)
    write_tables_to_sqlite(engine, tables)
    repo = OddsRepository(engine)
    assert repo.fetch_odds([1, 2]).height == 0
    payouts = repo.fetch_payouts([1])
    assert payouts.height == 1
    assert payouts["payout_yen"][0] == 1500.0
    refunds = repo.fetch_refunds([1, 2])
    assert refunds.height == 1


def test_dead_heat_keeps_both_trifecta_payout_rows() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    tables = _live_odds_tables()
    tables["payouts"] = tables["payouts"].vstack(
        pl.DataFrame(
            {
                "race_id": [1],
                "fetch_id": [4],
                "bet_type": ["trifecta"],
                "item_index": [1],
                "combination": ["1-2-4"],
                "amount_yen": [2200],
                "label": [None],
                "popularity": [2],
            }
        )
    )
    write_tables_to_sqlite(engine, tables)
    payouts = OddsRepository(engine).fetch_payouts([1]).sort(["first", "second", "third"])
    assert payouts.height == 2
    assert payouts["third"].to_list() == [3, 4]


def test_missing_odds_tables_return_empty_frames() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, {"source_fetches": pl.DataFrame(
        {
            "id": [1],
            "source_kind": ["open_api"],
            "fetched_at_utc": [datetime(2026, 2, 1, 2, 0, 0)],
            "available_at_utc": [datetime(2026, 2, 1, 2, 0, 0)],
        }
    )})
    repo = OddsRepository(engine)
    # Empty live tables exist after fixture DDL; drop them to mimic a schema without odds.
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE trifecta_odds"))
        conn.execute(text("DROP TABLE odds_snapshots"))
        conn.execute(text("DROP TABLE payouts"))
    assert repo.fetch_odds([1]).height == 0
    assert repo.fetch_payouts([1]).height == 0
    assert repo.fetch_refunds([1]).height == 0
