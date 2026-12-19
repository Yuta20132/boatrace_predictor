"""Compare two experiments on the same race IDs."""

from __future__ import annotations

from boatrace_predictor.evaluation.metrics import evaluate_races
from boatrace_predictor.models.finish_order.trifecta import TrifectaProbability


def common_race_ids(*prediction_maps: dict[int, list[TrifectaProbability]]) -> list[int]:
    if not prediction_maps:
        return []
    shared = set(prediction_maps[0])
    for mapping in prediction_maps[1:]:
        shared &= set(mapping)
    return sorted(shared)


def compare_experiments(
    left: dict[int, list[TrifectaProbability]],
    right: dict[int, list[TrifectaProbability]],
    labels: dict[int, tuple[int, int, int]],
) -> dict[str, object]:
    race_ids = [race_id for race_id in common_race_ids(left, right) if race_id in labels]
    if not race_ids:
        raise ValueError("experiments share no labeled races")
    left_metrics = evaluate_races({race_id: left[race_id] for race_id in race_ids}, labels)
    right_metrics = evaluate_races({race_id: right[race_id] for race_id in race_ids}, labels)
    return {
        "race_ids": race_ids,
        "race_count": len(race_ids),
        "left": left_metrics,
        "right": right_metrics,
        "delta_log_loss": float(right_metrics["log_loss"]) - float(left_metrics["log_loss"]),
        "delta_brier": float(right_metrics["brier"]) - float(left_metrics["brier"]),
    }
