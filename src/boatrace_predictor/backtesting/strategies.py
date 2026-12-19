"""Simple ticket selection. Odds are not model inputs."""

from __future__ import annotations

from boatrace_predictor.backtesting.expected_value import expected_value
from boatrace_predictor.models.finish_order.trifecta import TrifectaProbability


def select_top_ev_ticket(
    predictions: list[TrifectaProbability],
    odds: dict[tuple[int, int, int], float],
    *,
    min_ev: float = 1.0,
) -> tuple[tuple[int, int, int], float, float] | None:
    best: tuple[tuple[int, int, int], float, float] | None = None
    for row in predictions:
        combo = (row.first, row.second, row.third)
        if combo not in odds:
            continue
        ev = expected_value(row.probability, odds[combo])
        if ev < min_ev:
            continue
        if best is None or ev > best[2]:
            best = (combo, float(odds[combo]), ev)
    return best
