"""Search probability intervals on validation and replay frozen rules on test."""

from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations

import polars as pl

from boatrace_predictor.backtesting.votes import RULES, VoteRule


@dataclass(frozen=True)
class VoteGrid:
    start: float = 5
    stop: float = 25
    step: float = 1
    first: int = 4
    last: int = 8
    minimum: int = 300
    method: str = RULES[0]
    mode: str = "以上"

    def boundaries(self) -> list[float]:
        VoteRule(self.start, self.stop, self.method, self.mode)
        if self.method == RULES[3]:
            raise ValueError("確率を使う数え方を選んでください")
        if not 2 <= self.first <= self.last <= 8 or self.minimum < 1:
            raise ValueError("一致数は2〜8、最低購入件数は1以上で指定してください")
        if not 0 < self.step <= self.stop - self.start + 1e-10:
            raise ValueError("刻み幅は正の値で探索範囲内にしてください")
        # Decimal arithmetic keeps boundaries like 12.3 identical to manual entry.
        start, stop, step = map(lambda x: Decimal(str(x)), (self.start, self.stop, self.step))
        if (stop - start) % step:
            raise ValueError("探索範囲を等分できる刻み幅を指定してください")
        n = int((stop - start) / step)
        if n > 100:
            raise ValueError("探索範囲を狭めるか刻み幅を広げて100区間以内にしてください")
        return [float(start + i * step) for i in range(n + 1)]


def _scores(races: pl.DataFrame, rule: VoteRule, thresholds: range):
    # Evaluate the eight votes once per interval, sharing counts across thresholds.
    counts = rule.apply(races)["count"].fill_null(0).to_numpy()
    for k in thresholds:
        mask = counts >= k if rule.mode == "以上" else counts == k
        bets = int(mask.sum())
        hits = int(races["hit"].to_numpy()[mask].sum())
        net = int(races["net_yen"].to_numpy()[mask].sum())
        yield dict(
            threshold=k,
            low=rule.low,
            high=rule.high,
            method=rule.method,
            mode=rule.mode,
            bets=bets,
            hits=hits,
            net_yen=net,
            return_pct=(net + bets * 100) / bets if bets else None,
        )


def search_votes(races: pl.DataFrame, grid: VoteGrid) -> pl.DataFrame:
    validation = races.filter(pl.col("split") == "validation")
    if validation.is_empty():
        raise ValueError("2025年の検証データがありません")
    thresholds = range(grid.first, grid.last + 1)
    rows = [
        row
        for low, high in combinations(grid.boundaries(), 2)
        for row in _scores(validation, VoteRule(low, high, grid.method, grid.mode), thresholds)
    ]
    return (
        pl.DataFrame(rows, schema_overrides={"return_pct": pl.Float64})
        .with_columns(eligible=pl.col("bets") >= grid.minimum)
        .sort(
            ["eligible", "return_pct", "bets", "threshold", "low", "high"],
            descending=[True, True, True, False, False, False],
            nulls_last=True,
        )
    )


def finalists(ranking: pl.DataFrame, limit: int = 10) -> pl.DataFrame:
    """Include the top validation rows and the best eligible row for each vote count."""
    if limit < 1:
        raise ValueError("表示件数は1以上で指定してください")
    eligible = ranking.filter(pl.col("eligible")).with_row_index("rank", offset=1)
    return eligible.filter((pl.col("rank") <= limit) | pl.col("threshold").is_first_distinct())


def replay_votes(races: pl.DataFrame, candidates: pl.DataFrame) -> pl.DataFrame:
    test = races.filter(pl.col("split") == "test")
    if test.is_empty():
        raise ValueError("2026年の確認データがありません")
    rows = []
    for row in candidates.iter_rows(named=True):
        rule = VoteRule(row["low"], row["high"], row["method"], row["mode"])
        k = row["threshold"]
        result = next(_scores(test, rule, range(k, k + 1)))
        rows.append(
            {f"test_{key}": result[key] for key in ("bets", "hits", "net_yen", "return_pct")}
        )
    return candidates.hstack(
        pl.DataFrame(
            rows,
            schema={
                "test_bets": pl.Int64,
                "test_hits": pl.Int64,
                "test_net_yen": pl.Int64,
                "test_return_pct": pl.Float64,
            },
        )
    )
