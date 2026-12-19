"""Train the three conditional finish-order models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from boatrace_predictor.models.finish_order.first_place import FirstPlaceModel
from boatrace_predictor.models.finish_order.second_place import SecondPlaceModel
from boatrace_predictor.models.finish_order.third_place import ThirdPlaceModel
from boatrace_predictor.training.samples import (
    first_place_training_frame,
    labeled_trainable_entries,
    second_place_training_frame,
    third_place_training_frame,
)


@dataclass
class TrainedFinishOrderModels:
    first: FirstPlaceModel
    second: SecondPlaceModel
    third: ThirdPlaceModel
    feature_columns: list[str]


def train_finish_order_models(
    entries: pl.DataFrame,
    features: pl.DataFrame,
    feature_columns: list[str],
    params: dict[str, Any],
    seed: int,
) -> TrainedFinishOrderModels:
    labeled = labeled_trainable_entries(entries, features)
    if labeled.height == 0:
        raise ValueError("no trainable labeled rows")
    first_frame, first_labels = first_place_training_frame(labeled)
    second_frame, second_labels = second_place_training_frame(labeled)
    third_frame, third_labels = third_place_training_frame(labeled)
    first = FirstPlaceModel.train(first_frame, first_labels, feature_columns, params, seed)
    second = SecondPlaceModel.train(second_frame, second_labels, feature_columns, params, seed)
    third = ThirdPlaceModel.train(third_frame, third_labels, feature_columns, params, seed)
    return TrainedFinishOrderModels(first, second, third, feature_columns)


def save_finish_order_models(models: TrainedFinishOrderModels, model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    models.first.model.save(model_dir / "first_place.txt")
    models.second.model.save(model_dir / "second_place.txt")
    models.third.model.save(model_dir / "third_place.txt")
    (model_dir / "features.json").write_text(
        json.dumps({"feature_columns": models.feature_columns}, indent=2),
        encoding="utf-8",
    )


def load_finish_order_models(model_dir: Path) -> TrainedFinishOrderModels:
    from boatrace_predictor.models.finish_order.base import BinaryBooster

    payload = json.loads((model_dir / "features.json").read_text(encoding="utf-8"))
    feature_columns = list(payload["feature_columns"])
    first = FirstPlaceModel(BinaryBooster.load(model_dir / "first_place.txt"), feature_columns)
    second = SecondPlaceModel(
        BinaryBooster.load(model_dir / "second_place.txt"),
        feature_columns + ["conditioned_first"],
    )
    third = ThirdPlaceModel(
        BinaryBooster.load(model_dir / "third_place.txt"),
        feature_columns + ["conditioned_first", "conditioned_second"],
    )
    return TrainedFinishOrderModels(first, second, third, feature_columns)
