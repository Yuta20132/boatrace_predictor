"""Export LightGBM feature importance."""

from __future__ import annotations

import csv
from pathlib import Path

from boatrace_predictor.training.trainer import TrainedFinishOrderModels


def feature_importance_rows(models: TrainedFinishOrderModels) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for stage, model in (
        ("first", models.first),
        ("second", models.second),
        ("third", models.third),
    ):
        gains = model.model.booster.feature_importance(importance_type="gain")
        names = model.feature_columns
        for name, gain in zip(names, gains, strict=True):
            rows.append({"stage": stage, "feature": name, "gain": float(gain)})
    return rows


def write_feature_importance(models: TrainedFinishOrderModels, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = feature_importance_rows(models)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["stage", "feature", "gain"])
        writer.writeheader()
        writer.writerows(rows)
    return path
