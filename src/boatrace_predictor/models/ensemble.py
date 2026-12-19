"""Average trifecta probabilities from multiple runs."""

from __future__ import annotations

from boatrace_predictor.models.finish_order.trifecta import (
    TrifectaProbability,
    validate_trifecta_probs,
)


def ensemble_trifecta(
    members: list[list[TrifectaProbability]],
    weights: list[float] | None = None,
) -> list[TrifectaProbability]:
    if not members:
        raise ValueError("ensemble requires at least one member")
    if weights is None:
        weights = [1.0] * len(members)
    if len(weights) != len(members):
        raise ValueError("weights must match ensemble members")
    lookup: dict[tuple[int, int, int], float] = {}
    order: list[tuple[int, int, int]] = []
    for row in members[0]:
        key = (row.first, row.second, row.third)
        order.append(key)
        lookup[key] = 0.0
    weight_sum = sum(weights)
    if weight_sum <= 0:
        raise ValueError("ensemble weights must sum to a positive value")
    for member, weight in zip(members, weights, strict=True):
        validate_trifecta_probs(member)
        for row in member:
            lookup[(row.first, row.second, row.third)] += weight * row.probability
    averaged = [
        TrifectaProbability(first, second, third, lookup[(first, second, third)] / weight_sum)
        for first, second, third in order
    ]
    total = sum(row.probability for row in averaged)
    normalized = [
        TrifectaProbability(row.first, row.second, row.third, row.probability / total)
        for row in averaged
    ]
    validate_trifecta_probs(normalized)
    return normalized
