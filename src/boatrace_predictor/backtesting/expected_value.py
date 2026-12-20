"""Expected value from predicted probability and observed odds."""

from __future__ import annotations


def expected_value(probability: float, odds: float) -> float:
    return float(probability) * float(odds)
