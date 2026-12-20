"""Return rate and drawdown from settled tickets."""

from __future__ import annotations


def return_rate(stake: float, returned: float) -> float:
    if stake <= 0:
        return 0.0
    return returned / stake


def max_drawdown(equity: list[float]) -> float:
    if not equity:
        return 0.0
    peak = equity[0]
    worst = 0.0
    for value in equity:
        peak = max(peak, value)
        worst = min(worst, value - peak)
    return abs(worst)
