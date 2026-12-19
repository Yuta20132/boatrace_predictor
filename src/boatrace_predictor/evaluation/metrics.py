"""Race-level probability and ranking metrics."""

from __future__ import annotations

import math
from collections import defaultdict

from boatrace_predictor.models.finish_order.trifecta import (
    TrifectaProbability,
    validate_trifecta_probs,
)

LOG_EPS = 1e-15


def _combo_key(first: int, second: int, third: int) -> tuple[int, int, int]:
    return (first, second, third)


def race_log_loss(rows: list[TrifectaProbability], actual: tuple[int, int, int]) -> float:
    validate_trifecta_probs(rows)
    lookup = {_combo_key(r.first, r.second, r.third): r.probability for r in rows}
    prob = lookup[actual]
    return -math.log(max(prob, LOG_EPS))


def race_brier(rows: list[TrifectaProbability], actual: tuple[int, int, int]) -> float:
    validate_trifecta_probs(rows)
    total = 0.0
    for row in rows:
        target = 1.0 if (row.first, row.second, row.third) == actual else 0.0
        total += (row.probability - target) ** 2
    return total


def ranked_combinations(rows: list[TrifectaProbability]) -> list[tuple[int, int, int]]:
    ordered = sorted(rows, key=lambda r: (-r.probability, r.first, r.second, r.third))
    return [(r.first, r.second, r.third) for r in ordered]


def first_place_hit(rows: list[TrifectaProbability], actual_first: int) -> bool:
    best = ranked_combinations(rows)[0]
    return best[0] == actual_first


def top_k_hit(rows: list[TrifectaProbability], actual: tuple[int, int, int], k: int) -> bool:
    return actual in ranked_combinations(rows)[:k]


def calibration_table(
    predicted: list[float],
    hits: list[int],
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    if len(predicted) != len(hits):
        raise ValueError("predicted and hits must have the same length")
    bins: list[dict[str, float | int]] = []
    for index in range(n_bins):
        low = index / n_bins
        high = (index + 1) / n_bins
        selected = [
            (p, h)
            for p, h in zip(predicted, hits, strict=True)
            if (p >= low and (p < high or (index == n_bins - 1 and p <= high)))
        ]
        count = len(selected)
        bins.append(
            {
                "bin": index,
                "low": low,
                "high": high,
                "count": count,
                "mean_probability": (sum(p for p, _ in selected) / count) if count else 0.0,
                "hit_rate": (sum(h for _, h in selected) / count) if count else 0.0,
            }
        )
    return bins


def evaluate_races(
    predictions: dict[int, list[TrifectaProbability]],
    labels: dict[int, tuple[int, int, int]],
) -> dict[str, float | int]:
    race_ids = sorted(set(predictions) & set(labels))
    if not race_ids:
        raise ValueError("no overlapping race IDs to evaluate")
    log_losses = []
    briers = []
    first_hits = 0
    top1 = 0
    top5 = 0
    top10 = 0
    calib_probs: list[float] = []
    calib_hits: list[int] = []
    for race_id in race_ids:
        rows = predictions[race_id]
        actual = labels[race_id]
        log_losses.append(race_log_loss(rows, actual))
        briers.append(race_brier(rows, actual))
        first_hits += int(first_place_hit(rows, actual[0]))
        top1 += int(top_k_hit(rows, actual, 1))
        top5 += int(top_k_hit(rows, actual, 5))
        top10 += int(top_k_hit(rows, actual, 10))
        for row in rows:
            calib_probs.append(row.probability)
            calib_hits.append(int((row.first, row.second, row.third) == actual))
    n = len(race_ids)
    return {
        "race_count": n,
        "log_loss": sum(log_losses) / n,
        "brier": sum(briers) / n,
        "first_place_accuracy": first_hits / n,
        "trifecta_top1": top1 / n,
        "trifecta_top5": top5 / n,
        "trifecta_top10": top10 / n,
        "calibration": calibration_table(calib_probs, calib_hits),
    }


def group_metric_by_key(
    predictions: dict[int, list[TrifectaProbability]],
    labels: dict[int, tuple[int, int, int]],
    keys: dict[int, str],
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for race_id in set(predictions) & set(labels):
        grouped[keys[race_id]].append(race_id)
    result = {}
    for key, race_ids in grouped.items():
        subset_pred = {race_id: predictions[race_id] for race_id in race_ids}
        subset_labels = {race_id: labels[race_id] for race_id in race_ids}
        result[key] = evaluate_races(subset_pred, subset_labels)
    return result
