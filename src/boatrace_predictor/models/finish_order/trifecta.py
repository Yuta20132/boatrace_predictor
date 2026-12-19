"""Conditional trifecta probabilities for a six-boat race."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

BOATS = (1, 2, 3, 4, 5, 6)
PROB_SUM_TOLERANCE = 1e-6


@dataclass(frozen=True)
class TrifectaProbability:
    first: int
    second: int
    third: int
    probability: float


def trifecta_combinations(boats: tuple[int, ...] = BOATS) -> list[tuple[int, int, int]]:
    return list(permutations(boats, 3))


def normalize_candidate_probs(scores: dict[int, float]) -> dict[int, float]:
    clipped = {boat: max(float(score), 0.0) for boat, score in scores.items()}
    total = sum(clipped.values())
    if total <= 0:
        uniform = 1.0 / len(clipped)
        return {boat: uniform for boat in clipped}
    return {boat: score / total for boat, score in clipped.items()}


def combine_conditional_trifecta(
    first_probs: dict[int, float],
    second_probs: dict[int, dict[int, float]],
    third_probs: dict[tuple[int, int], dict[int, float]],
) -> list[TrifectaProbability]:
    """Multiply P(1着=i) * P(2着=j|i) * P(3着=k|i,j) for 120 combinations."""
    first_probs = normalize_candidate_probs(first_probs)
    rows: list[TrifectaProbability] = []
    for first, second, third in trifecta_combinations():
        p_first = first_probs[first]
        p_second = normalize_candidate_probs(second_probs[first])[second]
        p_third = normalize_candidate_probs(third_probs[(first, second)])[third]
        rows.append(
            TrifectaProbability(
                first=first,
                second=second,
                third=third,
                probability=p_first * p_second * p_third,
            )
        )
    total = sum(row.probability for row in rows)
    if total <= 0:
        raise ValueError("trifecta probabilities summed to zero")
    return [
        TrifectaProbability(row.first, row.second, row.third, row.probability / total)
        for row in rows
    ]


def validate_trifecta_probs(rows: list[TrifectaProbability]) -> None:
    combos = [(row.first, row.second, row.third) for row in rows]
    if len(rows) != 120:
        raise ValueError(f"expected 120 combinations, got {len(rows)}")
    if len(set(combos)) != 120:
        raise ValueError("duplicate trifecta combinations")
    for first, second, third in combos:
        if len({first, second, third}) != 3:
            raise ValueError("a boat is reused inside a combination")
        if any(boat not in BOATS for boat in (first, second, third)):
            raise ValueError("combination uses a boat outside 1-6")
    for row in rows:
        if row.probability < 0 or row.probability > 1:
            raise ValueError("probability outside [0, 1]")
    total = sum(row.probability for row in rows)
    if abs(total - 1.0) > PROB_SUM_TOLERANCE:
        raise ValueError(f"probability sum {total} differs from 1 by more than 1e-6")
